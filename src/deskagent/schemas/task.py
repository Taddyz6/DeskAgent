"""Model, execution, verification and task snapshots."""

from typing import Literal, Self

from pydantic import PositiveInt, model_validator

from ._base import Count, Description, Identifier, Milliseconds, Record
from .action import Action


class TokenUsage(Record):
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    cached_tokens: Count | None = None
    reasoning_tokens: Count | None = None


class ModelResponse(Record):
    task_id: Identifier
    request_id: Identifier
    frame_id: Identifier
    model_id: Identifier
    action: Action | None = None
    error: Identifier | None = None
    raw_output_ref: Identifier | None = None
    usage: TokenUsage | None = None
    latency_ms: Milliseconds

    @model_validator(mode="after")
    def check_single_outcome(self) -> Self:
        if (self.action is None) == (self.error is None):
            raise ValueError("supply exactly one action or error code")
        if self.action is not None and self.action.root.frame_id != self.frame_id:
            raise ValueError("model response and action reference different frames")
        return self


class ActionResult(Record):
    action_id: Identifier
    frame_id: Identifier
    status: Literal["DRY_RUN", "BLOCKED", "EXECUTED", "FAILED", "UNCERTAIN"]
    execute_ms: Milliseconds
    error: Identifier | None = None

    @model_validator(mode="after")
    def check_error_status(self) -> Self:
        if (self.status in ("BLOCKED", "FAILED", "UNCERTAIN")) != (
            self.error is not None
        ):
            raise ValueError(
                "blocked, failed and uncertain outcomes require an error code"
            )
        return self


class Feedback(Record):
    action_id: Identifier
    frame_id: Identifier
    after_frame_id: Identifier | None = None
    scope: Literal["action", "task"]
    verdict: Literal["PASS", "FAIL", "UNKNOWN"]
    evidence: Description
    verify_ms: Milliseconds

    @model_validator(mode="after")
    def check_evidence_frame(self) -> Self:
        if self.after_frame_id == self.frame_id:
            raise ValueError("verification needs a distinct follow-up frame")
        if self.verdict != "UNKNOWN" and self.after_frame_id is None:
            raise ValueError("a conclusive verdict needs a follow-up frame")
        return self


class StepRecord(Record):
    action: Action
    result: ActionResult | None = None
    feedback: Feedback | None = None
    retry_count: Count = 0
    elapsed_ms: Milliseconds | None = None

    @model_validator(mode="after")
    def check_step_links(self) -> Self:
        request = self.action.root
        for record in (self.result, self.feedback):
            if record and (
                record.action_id != request.action_id
                or record.frame_id != request.frame_id
            ):
                raise ValueError(
                    "step records must identify the same action and source frame"
                )
        if request.action in ("finish", "ask_user") and self.result is not None:
            raise ValueError(
                "control requests do not produce desktop execution results"
            )
        if self.feedback is not None and self.feedback.verdict != "UNKNOWN":
            if request.action == "ask_user":
                raise ValueError(
                    "a request for user input has no conclusive desktop outcome"
                )
            if request.action != "finish" and (
                self.result is None or self.result.status in ("DRY_RUN", "BLOCKED")
            ):
                raise ValueError(
                    "a conclusive desktop verdict requires an attempted execution"
                )
        return self


class TaskState(Record):
    task_id: Identifier
    instruction: Description
    success_condition: Description
    status: Literal[
        "PENDING",
        "RUNNING",
        "WAITING_FOR_USER",
        "PAUSED",
        "SUCCESS",
        "FAILED",
        "CANCELLED",
    ] = "PENDING"
    current_step: Count = 0
    max_steps: PositiveInt = 30
    retry_count: Count = 0
    active_app: Description | None = None
    completed_subtasks: tuple[Identifier, ...] = ()
    action_history: tuple[StepRecord, ...] = ()
    api_calls: Count = 0
    usage: TokenUsage | None = None
    errors: tuple[Identifier, ...] = ()

    @model_validator(mode="after")
    def check_checkpoint(self) -> Self:
        if not len(self.action_history) <= self.current_step <= self.max_steps:
            raise ValueError(
                "history length, issued steps and max_steps are inconsistent"
            )
        action_ids = [step.action.root.action_id for step in self.action_history]
        if len(set(action_ids)) != len(action_ids):
            raise ValueError(
                "action identifiers must be unique within retained history"
            )
        if self.status == "SUCCESS":
            last = self.action_history[-1].feedback if self.action_history else None
            if last is None or last.scope != "task" or last.verdict != "PASS":
                raise ValueError(
                    "SUCCESS requires final passing evidence for the task goal"
                )
        return self
