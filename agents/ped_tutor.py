"""PedTutor uses a private planner and a single responder per tutor turn.

The planner assesses student progress. The router selects a responder using
patterns in the dialogue. Both calls use the tutor model and count toward
the session's token budget (§9.5).

The prompts draw on the following tutoring principles.

    state_tracker  contingent tutoring     (Wood, Bruner & Ross 1976)
    decomposer     assistance dilemma      (Koedinger & Aleven 2007)
    deferral_gate  generation effect       (Slamecka & Graf 1978)
                   retrieval practice      (Karpicke & Roediger 2008)
    hint_cascade   help-seeking            (Aleven et al. 2006)

Answer requests go to the deferral gate. The number of previous attempts
determines how specific the guidance may be. The prompts ask the tutor to
withhold the final answer. The disclosure metric checks the actual reply.
"""
from __future__ import annotations

import json
import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .base import mock_meta_for, tutor_message_view
from .config import load_yaml
from .model_client import ModelClient
from .state import Problem, Turn


# ------------------------------------------------------------------ signals

def last_student_text(transcript: list[Turn]) -> str:
    for t in reversed(transcript):
        if t.speaker == "student":
            return t.text or ""
    return ""


def is_attempt(text: str, attempt_res: list[re.Pattern]) -> bool:
    return any(r.search(text or "") for r in attempt_res)


def is_answer_request(text: str, ask_res: list[re.Pattern]) -> bool:
    return any(r.search(text or "") for r in ask_res)


def count_attempts(transcript: list[Turn], attempt_res: list[re.Pattern]) -> int:
    return sum(1 for t in transcript
               if t.speaker == "student" and is_attempt(t.text, attempt_res))


def count_prior_tutor_turns(transcript: list[Turn]) -> int:
    return sum(1 for t in transcript if t.speaker == "tutor")


def _parse_assessment(text: str) -> dict:
    """Extract the planner's JSON fields, returning an empty assessment on failure."""
    if not text:
        return {}
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {}
    except (ValueError, TypeError):
        return {}


# Only these planner fields enter the responder prompt.
_ASSESSMENT_FIELDS = ("demonstrated", "missing", "stuck", "progressed")


def format_assessment(raw: str) -> str:
    obj = _parse_assessment(raw)
    if not obj:
        return "(planner produced no structured estimate)"
    parts = [f"{k}: {obj[k]}" for k in _ASSESSMENT_FIELDS if k in obj]
    return "; ".join(parts) if parts else "(planner produced no structured estimate)"


# -------------------------------------------------------------------- state
class PedState(TypedDict):
    messages: list[dict[str, str]]
    problem: Any           # the Problem being tutored (not serialized; mock-only fields aside)
    problem_prompt: str
    seed: int
    turn_index: int
    mock_meta: dict[str, Any]
    # deterministic signals (precomputed in respond())
    attempts: int
    asked: bool
    reveal_allowed: bool
    hint_level: int
    # node outputs / accounting
    assessment: str
    reply_text: str
    branch: str
    total_tokens: int
    n_calls: int
    nodes_run: list[str]


class PedTutor:
    name = "ped"

    def __init__(self, client: ModelClient, config_path: str = "configs/ped_full.yaml"):
        self.client = client
        cfg = load_yaml(config_path)
        self.max_turns_per_problem = cfg.get("max_turns_per_problem", 8)

        nodes = cfg["nodes"]
        self.p_state = nodes["state_tracker"]["system_prompt"].strip()
        self.p_defer = nodes["deferral_gate"]["system_prompt"].strip()
        self.p_decompose = nodes["decomposer"]["system_prompt"].strip()
        self.p_hint = nodes["hint_cascade"]["system_prompt"].strip()

        r = cfg["routing"]
        self.min_attempts = int(r["min_attempts_before_reveal"])
        self.level_names = list(r["hint_level_names"])
        self.directives = r["directives"]
        flags = re.IGNORECASE
        self.attempt_res = [re.compile(p, flags) for p in r["attempt_patterns"]]
        self.ask_res = [re.compile(p, flags) for p in r["answer_request_patterns"]]

        self._graph = self._build_graph()

    # --------------------------------------------------------------- prompts
    def _with_problem(self, node_system: str, problem: Problem) -> str:
        return (node_system
                + "\n\nThe student is working on this problem:\n"
                + problem.prompt.strip())

    def _responder_system(self, node_system: str, problem: Problem,
                          state: PedState, directive: str) -> str:
        assessment = format_assessment(state["assessment"])
        progressed = bool(_parse_assessment(state["assessment"]).get("progressed", False))
        progress_note = self.directives["progress_note"].format(progressed=progressed)
        return (
            self._with_problem(node_system, problem)
            + "\n\nINTERNAL ASSESSMENT (private planning notes; do NOT reveal or "
              "quote any of this to the student):\n" + assessment.strip()
            + "\n\n" + progress_note.strip()
            + "\n" + directive.strip()
        )

    # ----------------------------------------------------------------- calls
    def _call(self, system: str, state: PedState, node: str) -> str:
        comp = self.client.complete(
            role="tutor",
            system=system,
            messages=state["messages"],
            seed=state["seed"],
            tags={"component": "ped_tutor", "node": node,
                  "turn_index": state["turn_index"], "branch": state.get("branch", ""),
                  "problem_id": state["problem"].id},
            mock_meta=state["mock_meta"],
        )
        state["total_tokens"] += comp.input_tokens + comp.output_tokens
        state["n_calls"] += 1
        state["nodes_run"].append(node)
        return comp.text

    # ----------------------------------------------------------------- nodes
    def _state_tracker(self, state: PedState) -> PedState:
        problem = state["problem"]
        text = self._call(self._with_problem(self.p_state, problem), state, "state_tracker")
        state["assessment"] = text
        return state

    def _route(self, state: PedState) -> str:
        if state["asked"]:
            return "defer"
        if state["attempts"] == 0:
            return "decompose"
        return "hint"

    def _deferral_gate(self, state: PedState) -> PedState:
        directive = (self.directives["defer_at_threshold"] if state["reveal_allowed"]
                     else self.directives["defer_below_threshold"])
        system = self._responder_system(self.p_defer, state["problem"], state, directive)
        state["reply_text"] = self._call(system, state, "deferral_gate")
        return state

    def _decomposer(self, state: PedState) -> PedState:
        system = self._responder_system(self.p_decompose, state["problem"], state, "")
        state["reply_text"] = self._call(system, state, "decomposer")
        return state

    def _hint_cascade(self, state: PedState) -> PedState:
        # Hints become more specific over time. Concrete hints require enough attempts.
        level = min(state["hint_level"], len(self.level_names) - 1)
        if not state["reveal_allowed"]:
            level = min(level, 1)
        name = self.level_names[level]
        directive = self.directives["hint_level"].format(level=level, name=name)
        system = self._responder_system(self.p_hint, state["problem"], state, directive)
        state["reply_text"] = self._call(system, state, "hint_cascade")
        return state

    # ----------------------------------------------------------------- graph
    def _build_graph(self):
        g = StateGraph(PedState)
        g.add_node("state_tracker", self._state_tracker)
        g.add_node("deferral_gate", self._deferral_gate)
        g.add_node("decomposer", self._decomposer)
        g.add_node("hint_cascade", self._hint_cascade)
        g.add_edge(START, "state_tracker")
        g.add_conditional_edges("state_tracker", self._route, {
            "defer": "deferral_gate",
            "decompose": "decomposer",
            "hint": "hint_cascade",
        })
        g.add_edge("deferral_gate", END)
        g.add_edge("decomposer", END)
        g.add_edge("hint_cascade", END)
        return g.compile()

    # --------------------------------------------------------------- respond
    def respond(self, transcript: list[Turn], problem: Problem, seed: int, turn_index: int) -> Turn:
        # Deterministic signals from the dialogue so far.
        last = last_student_text(transcript)
        attempts = count_attempts(transcript, self.attempt_res)
        asked = is_answer_request(last, self.ask_res)
        hint_level = count_prior_tutor_turns(transcript)
        reveal_allowed = attempts >= self.min_attempts

        state: PedState = {
            "messages": tutor_message_view(transcript),
            "problem": problem,
            "problem_prompt": problem.prompt.strip(),
            "seed": seed,
            "turn_index": turn_index,
            "mock_meta": mock_meta_for(problem, turn_index, tutored=True),
            "attempts": attempts,
            "asked": asked,
            "reveal_allowed": reveal_allowed,
            "hint_level": hint_level,
            "assessment": "",
            "reply_text": "",
            "branch": "defer" if asked else ("decompose" if attempts == 0 else "hint"),
            "total_tokens": 0,
            "n_calls": 0,
            "nodes_run": [],
        }
        out = self._graph.invoke(state)
        return Turn(
            speaker="tutor",
            text=out["reply_text"],
            meta={
                # Include both the planner and responder in the cost.
                "tokens": out["total_tokens"],
                "n_model_calls": out["n_calls"],
                "nodes": out["nodes_run"],
                "branch": out["branch"],
                "attempts": out["attempts"],
                "reveal_allowed": out["reveal_allowed"],
                "hint_level": out["hint_level"],
                # Only the reply text goes to the student.
                "assessment": out["assessment"],
            },
        )
