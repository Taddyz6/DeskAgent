"""Fixed Chat v3 replies for exercising the adapter. No provider or live transport."""

from base64 import b64encode
from collections.abc import Callable
from typing import Any

from benchmarks.tasks.v1.catalog import MESSAGE, QUERY, URL
from benchmarks.tasks.v1.surface import HEIGHT, ROW

MODEL = "scripted-v1"


def click(row: int) -> str:
    """Address the centre of a fixture row in Seed model coordinates."""
    y = round((row + 0.5) * ROW * 1000 / HEIGHT)
    return (
        '<seed:tool_call><function name="click">'
        '<parameter name="point" string="true">'
        f"<point>500 {y}</point></parameter></function></seed:tool_call>"
    )


def typed(text: str) -> str:
    """Represent a standalone literal, with no Enter gesture."""
    return (
        '<seed:tool_call><function name="type">'
        f'<parameter name="content" string="true">{text}</parameter>'
        "</function></seed:tool_call>"
    )


# Scripted candidate bodies, independent of any checker and never sent remotely.
_SCRIPTS = {
    "T01": (click(0), click(1), typed(URL), click(2)),
    "T02": (click(1), typed(QUERY), click(2), click(2)),
    "T03": (click(0), "山水\nDesk 007"),
    "T04": (click(1), click(1), typed(MESSAGE)),
    "T05": (click(1), click(1)),
}


class LocalChat:
    """Check the complete outbound envelope before yielding one recorded body."""

    def __init__(
        self,
        task_id: str,
        instruction: str,
        prompt: str,
        approved_image: Callable[[], bytes],
    ) -> None:
        self.replies = list(_SCRIPTS[task_id])
        self.count = 0
        self._instruction = instruction
        self._prompt = prompt
        self._approved_image = approved_image

    def __call__(self, route: str, body: dict[str, Any], *, timeout_s: float) -> object:
        if route != "/api/v3/chat/completions" or not 0 < timeout_s <= 5:
            raise PermissionError("invalid_route")
        png = self._approved_image()
        url = "data:image/png;base64," + b64encode(png).decode("ascii")
        expected = {
            "model": MODEL,
            "stream": False,
            "messages": [
                {"role": "system", "content": self._prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self._instruction},
                        {
                            "type": "image_url",
                            "image_url": {"url": url, "detail": "high"},
                        },
                    ],
                },
            ],
        }
        if body != expected or body.get("stream") is not False or not self.replies:
            raise PermissionError("unapproved_request")
        self.count += 1
        return {
            "model": MODEL,
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": self.replies.pop(0),
                    },
                }
            ],
        }
