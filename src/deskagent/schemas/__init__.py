"""Stable import path for the six shared contracts."""

from typing import Final

from .action import Action
from .observation import Observation
from .task import ActionResult, Feedback, ModelResponse, TaskState

SCHEMA_VERSION: Final = "deskagent.contracts.v1"

__all__ = [
    "SCHEMA_VERSION",
    "Action",
    "ActionResult",
    "Feedback",
    "ModelResponse",
    "Observation",
    "TaskState",
]
