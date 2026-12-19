"""In-memory message replay using the same checks as the Chat adapter."""

from collections.abc import Callable
from dataclasses import dataclass

from deskagent.models.base import BaseGUIModel, Completion
from deskagent.schemas.task import TokenUsage


@dataclass(frozen=True, kw_only=True, repr=False)
class MockGUIModel(BaseGUIModel):
    """Replay a supplied message body and optional synthetic token counts."""

    content: str
    usage: TokenUsage | None = None

    def _prepare(self, instruction: str, png: bytes) -> Callable[[], Completion]:
        return lambda: Completion(self.content, self.usage)
