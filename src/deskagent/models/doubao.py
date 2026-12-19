"""Offline Ark Chat v3 envelope adapter. All transport is caller-supplied."""

from base64 import b64encode
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from deskagent.models.base import BaseGUIModel, Completion
from deskagent.schemas.task import TokenUsage


class ChatTransport(Protocol):
    """Run one non-streaming attempt with no internal retries.

    Enforce timeout_s in the transport and raise TimeoutError on expiry.
    ConnectionError signals a transient failure. Other OSErrors are terminal.
    """

    def __call__(
        self, route: str, body: dict[str, Any], *, timeout_s: float
    ) -> object: ...


def _object(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("expected Chat object")
    return value


def _usage(value: object) -> tuple[TokenUsage | None, int | None]:
    if value is None:
        return None, None
    data = _object(value)
    prompt = data.get("prompt_tokens_details")
    completion = data.get("completion_tokens_details")
    counts = TokenUsage(
        input_tokens=data.get("prompt_tokens"),
        output_tokens=data.get("completion_tokens"),
        cached_tokens=None if prompt is None else _object(prompt).get("cached_tokens"),
        reasoning_tokens=(
            None if completion is None else _object(completion).get("reasoning_tokens")
        ),
    )
    total = data.get("total_tokens")
    if total is not None:
        if type(total) is not int or total < 0:
            raise ValueError("invalid token total")
        minimum = (counts.input_tokens or counts.cached_tokens or 0) + (
            counts.output_tokens or counts.reasoning_tokens or 0
        )
        complete = counts.input_tokens is not None and counts.output_tokens is not None
        if total < minimum or (complete and total != minimum):
            raise ValueError("inconsistent token total")
    return counts, total


def _content(reply: dict[str, Any]) -> str | None:
    choices = reply.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        return None
    choice = choices[0]
    if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
        return None
    message = choice["message"]
    if choice.get("finish_reason") != "stop" or message.get("role") != "assistant":
        return None
    if any(
        message.get(key) is not None
        for key in ("tool_calls", "function_call", "refusal")
    ):
        return None
    content = message.get("content")
    return content if isinstance(content, str) else None


@dataclass(frozen=True, kw_only=True, repr=False)
class DoubaoGUIModel(BaseGUIModel):
    """Send reviewed text and PNG to an injected Chat v3 replay transport.

    Supply a trusted, fixed protocol prompt at assembly time. The parser owns
    the message grammar. No credentials, SDK, network client or raw logs here.
    """

    transport: ChatTransport
    system_prompt: str

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.system_prompt, str) or not self.system_prompt.strip():
            raise ValueError("expected a fixed protocol prompt")

    def _prepare(self, instruction: str, png: bytes) -> Callable[[], Completion]:
        data_url = "data:image/png;base64," + b64encode(png).decode("ascii")
        parts = [
            {"type": "text", "text": instruction},
            {"type": "image_url", "image_url": {"url": data_url, "detail": "high"}},
        ]
        body = {
            "model": self.model_id,
            "stream": False,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": parts},
            ],
        }
        return lambda: self._send(body)

    def _send(self, body: dict[str, Any]) -> Completion:
        raw = self.transport("/api/v3/chat/completions", body, timeout_s=self.timeout_s)
        reply = _object(raw)
        # Even an unusable reply can disprove the cost assumptions.
        usage, total = _usage(reply.get("usage"))
        if reply.get("error") is not None:
            return Completion(None, usage, total, "provider_error")
        if reply.get("model") != self.model_id:
            return Completion(None, usage, total, "model_mismatch")
        content = _content(reply)
        if content is None or not content.strip():
            return Completion(None, usage, total, "invalid_message")
        return Completion(content, usage, total)
