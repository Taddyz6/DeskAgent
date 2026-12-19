"""Structural ports for adapters and the orchestrator. All methods are declarations."""

from typing import Literal, Protocol

from .schemas import (
    Action,
    ActionResult,
    Feedback,
    ModelResponse,
    Observation,
    TaskState,
)
from .schemas.action import Point


class Perception(Protocol):
    def observe(self) -> Observation: ...


class GUIModel(Protocol):
    def predict_action(
        self, task: TaskState, observation: Observation
    ) -> ModelResponse: ...

    def locate_element(self, observation: Observation, target: str) -> Point | None:
        """Return a point in raw screenshot pixels for this frame, or no match."""
        ...


class ActionValidator(Protocol):
    def validate(self, action: Action, observation: Observation) -> None:
        """Raise ValueError for stale frames, unresolved elements or out-of-region coordinates."""
        ...


class SafetyPolicy(Protocol):
    def allow_model_request(self, task: TaskState, observation: Observation) -> bool:
        """Check upload scope, privacy, authorization and budget before a live request."""
        ...

    def review(
        self, task: TaskState, action: Action, observation: Observation
    ) -> Literal["ALLOW", "CONFIRM", "DENY"]: ...


class Executor(Protocol):
    def execute(
        self, action: Action, observation: Observation, *, dry_run: bool = True
    ) -> ActionResult:
        """Live implementations recheck the authorized action and current context before input."""
        ...


class Verifier(Protocol):
    def verify(
        self,
        task: TaskState,
        before: Observation,
        action: Action,
        result: ActionResult | None,
        after: Observation | None,
    ) -> Feedback: ...


class Evaluator(Protocol):
    """Independent benchmark boundary. The orchestrator must not receive this capability."""

    def evaluate(self, task: TaskState) -> Literal["PASS", "FAIL", "UNKNOWN"]: ...
