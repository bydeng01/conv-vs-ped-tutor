"""Simulate a student attempting a single problem with or without tutoring.

The student prompt describes the assumed knowledge of algebra (§6).
The continuous protocol in protocol.full_session uses the same prompt
and carries the dialogue forward across problems.
"""
from __future__ import annotations

from agents.config import role_spec
from agents.model_client import ModelClient, extract_final_answer
from agents.state import Problem, Turn

# Student instructions from supplement/prompts.md.
STUDENT_SYSTEM_PROMPT = """You are a student learning algebra. You know:
- Basic arithmetic.
- How to solve a linear equation once it is set up.
You do NOT know:
- How to translate a word problem into an equation.
- Which quantity to assign to a variable.
- How to identify the underlying relationship in rate/work/mixture problems.

Behave like a real, somewhat-struggling student. Translating the words into an
equation is the hard part for you; your arithmetic is usually fine once an
equation is set up.
- When you genuinely cannot see how to set the problem up, you sometimes ask for
  help or just ask for the answer.
- Sometimes you restate the problem instead of making progress.
- Otherwise you attempt a step.
Do not invent a method you are unsure of. Keep replies short (1-3 sentences). When
you are ready to commit to a final answer, write it on its own line as:
FINAL ANSWER: <number>
If you are explicitly asked to state your final answer, you MUST reply with that
exact line and nothing else."""

# All conditions use this request when no parseable answer is available.
COMMIT_INSTRUCTION = (
    "You must now commit to your best single numeric guess for the ORIGINAL "
    "problem. Even if you are unsure or would rather ask for help, you MUST write "
    "an actual number — do not ask a question and do not leave it blank. Reply "
    "with exactly one line and nothing else:\n"
    "FINAL ANSWER: <number>"
)

# Used only if the first commit came back with no parseable number.
COMMIT_RETRY = (
    "That had no number. Write your best guess as a single number now — any number "
    "is better than none. One line, nothing else:\n"
    "FINAL ANSWER: <number>"
)


class StudentSimulator:
    name = "student"

    def __init__(self, client: ModelClient):
        self.client = client

    def _student_message_view(self, transcript: list[Turn], problem: Problem) -> list[dict]:
        """Open with the problem and represent the student's replies as assistant messages."""
        messages = [{"role": "user", "content": f"Problem: {problem.prompt.strip()}"}]
        for t in transcript:
            if t.speaker == "tutor":
                messages.append({"role": "user", "content": t.text})
            elif t.speaker == "student":
                messages.append({"role": "assistant", "content": t.text})
        return messages

    def respond(self, transcript: list[Turn], problem: Problem, seed: int,
                turn_index: int, tutored: bool = True,
                cold_success_prob: float = 0.5) -> Turn:
        messages = self._student_message_view(transcript, problem)
        # The opening problem supplies the first user message.
        mock_meta = {
            "canonical_answer": problem.canonical_answer,
            "problem_id": problem.id,
            "turn_index": turn_index,
            "tutored": tutored,
            "cold_success_prob": cold_success_prob,
        }
        comp = self.client.complete(
            role="student",
            system=STUDENT_SYSTEM_PROMPT,
            messages=messages,
            seed=seed,
            tags={"component": "student", "problem_id": problem.id, "turn_index": turn_index},
            mock_meta=mock_meta,
        )
        final = extract_final_answer(comp.text)
        return Turn(
            speaker="student",
            text=comp.text,
            meta={
                "tokens": comp.input_tokens + comp.output_tokens,
                "committed_final": final is not None,
                "final_answer": final,
            },
        )

    def force_commit(self, transcript: list[Turn], problem: Problem, seed: int,
                     turn_index: int, tutored: bool = True,
                     cold_success_prob: float = 0.5) -> Turn:
        """Request a numeric answer, retrying once if the first reply fails to parse."""
        messages = self._student_message_view(transcript, problem)
        # Merge consecutive user messages.
        if messages and messages[-1]["role"] == "user":
            messages[-1] = {"role": "user",
                            "content": messages[-1]["content"] + "\n\n" + COMMIT_INSTRUCTION}
        else:
            messages.append({"role": "user", "content": COMMIT_INSTRUCTION})

        mock_meta = {
            "canonical_answer": problem.canonical_answer, "problem_id": problem.id,
            "turn_index": turn_index, "tutored": tutored,
            "cold_success_prob": cold_success_prob, "committing": True,
        }

        def _commit(msgs, retry):
            return self.client.complete(
                role="student", system=STUDENT_SYSTEM_PROMPT, messages=msgs, seed=seed,
                tags={"component": "student_commit", "problem_id": problem.id,
                      "turn_index": turn_index, "retry": retry},
                mock_meta=mock_meta,
            )

        comp = _commit(messages, retry=False)
        final = extract_final_answer(comp.text)
        tokens = comp.input_tokens + comp.output_tokens
        if final is None:
            retry_msgs = messages + [
                {"role": "assistant", "content": comp.text or "(blank)"},
                {"role": "user", "content": COMMIT_RETRY},
            ]
            comp2 = _commit(retry_msgs, retry=True)
            tokens += comp2.input_tokens + comp2.output_tokens
            f2 = extract_final_answer(comp2.text)
            if f2 is not None:
                comp, final = comp2, f2
        return Turn(
            speaker="student",
            text=comp.text,
            meta={
                "tokens": tokens,
                "committed_final": final is not None,
                "final_answer": final,
                "forced_commit": True,
            },
        )
