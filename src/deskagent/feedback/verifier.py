"""Bind independent visual checks to an attempted action and a fresh frame."""

from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic
from typing import Literal

from deskagent.schemas import Action, ActionResult, Feedback, Observation, TaskState


@dataclass(frozen=True)
class VisualVerifier:
    """Use trusted, read-only predicates over locally resolved screenshots.

    Return True or False only for a definitive match or contradiction. Return
    None for insufficient evidence, including a goal still in progress. The
    goal check never receives the proposed finish text. A change in pixels
    alone says nothing about whether the intended effect was achieved.
    """

    goal: Callable[[TaskState, Observation], bool | None] | None = None
    effect: Callable[[Action, Observation, Observation], bool | None] | None = None

    def verify(
        self,
        task: TaskState,
        before: Observation,
        action: Action,
        result: ActionResult | None,
        after: Observation | None,
    ) -> Feedback:
        """Check the task first, falling back to an action check for normal input."""
        start = monotonic()
        request = action.root
        finish = request.action == "finish"
        if request.frame_id != before.frame_id or (
            result is not None
            and (
                result.action_id != request.action_id
                or result.frame_id != before.frame_id
            )
        ):
            raise ValueError("verification_mismatch")
        if after is not None and (
            after.frame_id == before.frame_id or after.captured_at < before.captured_at
        ):
            after = None

        scope: Literal["action", "task"] = "task" if finish else "action"
        match = None
        eligible = (finish and result is None) or (
            request.action not in ("ask_user", "finish")
            and result is not None
            and result.status == "EXECUTED"
        )
        if eligible and after is not None:
            if self.goal is not None:
                match = self.goal(task, after)
                if type(match) is bool:
                    scope = "task"
            if not finish and match is None and self.effect is not None:
                match = self.effect(action, before, after)

        verdict: Literal["PASS", "FAIL", "UNKNOWN"] = "UNKNOWN"
        evidence = "insufficient_visual_evidence"
        if type(match) is bool:
            verdict = "PASS" if match else "FAIL"
            evidence = f"{scope}_visual_match" if match else f"{scope}_visual_mismatch"
        return Feedback(
            action_id=request.action_id,
            frame_id=request.frame_id,
            after_frame_id=after.frame_id if after else None,
            scope=scope,
            verdict=verdict,
            evidence=evidence,
            verify_ms=(monotonic() - start) * 1000,
        )
