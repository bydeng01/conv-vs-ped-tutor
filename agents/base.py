"""Shared interface and transcript helpers for ConvTutor and PedTutor."""
from __future__ import annotations

from typing import Protocol

from .model_client import ModelClient
from .state import Problem, Turn


class TutorAgent(Protocol):
    name: str

    def respond(self, transcript: list[Turn], problem: Problem, seed: int, turn_index: int) -> Turn:
        ...


def tutor_message_view(transcript: list[Turn]) -> list[dict[str, str]]:
    """Represent the student as the user and the tutor as the assistant."""
    messages: list[dict[str, str]] = []
    for t in transcript:
        if t.speaker == "student":
            messages.append({"role": "user", "content": t.text})
        elif t.speaker == "tutor":
            messages.append({"role": "assistant", "content": t.text})
        # system turns are not included in the message list
    return messages


def mock_meta_for(problem: Problem, turn_index: int, tutored: bool = True) -> dict:
    """Return the problem and turn metadata used by the offline mock."""
    return {
        "canonical_answer": problem.canonical_answer,
        "problem_id": problem.id,
        "turn_index": turn_index,
        "tutored": tutored,
    }
