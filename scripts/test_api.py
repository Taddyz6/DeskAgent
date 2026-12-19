"""Replay three synthetic Ark Chat Completions and emit redacted JSON receipts."""

import argparse
import base64
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any, NoReturn

from deskagent.schemas.task import TokenUsage

FIXTURES = Path(__file__).resolve().parents[1] / "tests/fixtures/api_smoke"
CHAT_PATH = "/api/v3/chat/completions"
PNG_SHA256 = "e632a217881227254cee482a4dbf323bac089cd6a6e6bb1f7973f5bdd0580ecf"
CASES = ("text", "image", "gui")
TEXT_PROMPT = "Reply with exactly OK."
IMAGE_PROMPT = "What colour is the centre square? Reply in uppercase English."
GUI_PROMPT = "Click the centre of the blue square."
CLICK_PROMPT = (
    "Return one click on the target in this form, replacing X and Y with "
    "integers from 0 to 999 relative to the whole image, origin top left: "
    '<seed:tool_call><function name="click"><parameter name="point" string="true">'
    "<point>X Y</point></parameter></function></seed:tool_call>"
)
# One documented Seed action from the text field, never evaluated or executed.
CLICK_BLOCK = re.compile(
    r'<seed:tool_call>\s*<function name="click">\s*'
    r'<parameter name="point" string="true">\s*<point>([0-9]{1,3}) ([0-9]{1,3})'
    r"</point>\s*</parameter>\s*</function>\s*</seed:tool_call>"
)
Completion = Callable[[str, dict[str, Any]], object]


@dataclass(frozen=True)
class LiveCheck:
    """Simulate a single-request preflight using attestations, never credentials."""

    authorized: bool = False
    key_available: bool = False
    input_fen_per_million: int | None = None
    output_fen_per_million: int | None = None
    input_token_bound: int | None = None
    output_token_bound: int | None = None
    budget_fen: int | None = None

    def blocker(self) -> str:
        """Return the first unmet condition, including the P0 transport boundary."""
        if self.authorized is not True:
            return "not_authorized"
        if self.key_available is not True:
            return "missing_key"
        # Compare in millionths of a fen. Rounding down could admit an overrun.
        cost = 0
        for price, bound in (
            (self.input_fen_per_million, self.input_token_bound),
            (self.output_fen_per_million, self.output_token_bound),
        ):
            if type(price) is not int or price <= 0:
                return "missing_price"
            if type(bound) is not int or bound <= 0:
                return "missing_token_bound"
            cost += price * bound
        if type(self.budget_fen) is not int or self.budget_fen < 0:
            return "missing_budget"
        if cost > self.budget_fen * 1_000_000:
            return "over_budget"
        return "live_unavailable"


def _build_request(case: str) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    content: str | list[dict[str, Any]]
    if case == "text":
        content = TEXT_PROMPT
    else:
        data = (FIXTURES / "blue_square.png.b64").read_text(encoding="ascii").strip()
        if case == "gui":
            messages.append({"role": "system", "content": CLICK_PROMPT})
            prompt = GUI_PROMPT
        else:
            prompt = IMAGE_PROMPT
        content = [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{data}", "detail": "high"},
            },
        ]
    messages.append({"role": "user", "content": content})
    return {"model": "fixture-only", "messages": messages, "stream": False}


def _check_fixture_image(parts: list, expected_prompt: str) -> None:
    match parts:
        case [
            {"type": "text", "text": str(prompt)},
            {"type": "image_url", "image_url": {"url": str(url), "detail": "high"}},
        ] if prompt == expected_prompt:
            prefix, _, encoded = url.partition(",")
            if prefix == "data:image/png;base64":
                png = base64.b64decode(encoded, validate=True)
                if sha256(png).hexdigest() == PNG_SHA256:
                    return
    raise ValueError("expected the fixture instruction and synthetic PNG")


def fixture_completion(route: str, body: dict[str, Any]) -> dict:
    """Match the offline Chat envelope and known image before replaying a reply."""
    if route != CHAT_PATH or body.get("model") != "fixture-only":
        raise ValueError("unsupported fixture request")
    if body.get("stream") is not False or "tools" in body:
        raise ValueError("expected non-streaming Chat without tools")
    match body.get("messages"):
        case [{"role": "user", "content": str(prompt)}] if prompt == TEXT_PROMPT:
            case_name = "text"
        case [{"role": "user", "content": list(parts)}]:
            _check_fixture_image(parts, IMAGE_PROMPT)
            case_name = "image"
        case [
            {"role": "system", "content": str(system)},
            {"role": "user", "content": list(parts)},
        ] if system == CLICK_PROMPT:
            _check_fixture_image(parts, GUI_PROMPT)
            case_name = "gui"
        case _:
            raise ValueError("invalid fixture messages")
    data = (FIXTURES / f"{case_name}.json").read_text(encoding="utf-8")
    return _object(json.loads(data))


def _object(value: object) -> dict:
    if not isinstance(value, dict):
        raise ValueError("expected an object")
    return value


def _optional_object(value: object) -> dict:
    return {} if value is None else _object(value)


def _read_usage(value: object) -> dict[str, int | None]:
    usage = _optional_object(value)
    prompt = _optional_object(usage.get("prompt_tokens_details"))
    completion = _optional_object(usage.get("completion_tokens_details"))
    counts = TokenUsage(
        input_tokens=usage.get("prompt_tokens"),
        output_tokens=usage.get("completion_tokens"),
        cached_tokens=prompt.get("cached_tokens"),
        reasoning_tokens=completion.get("reasoning_tokens"),
    )
    for detail, parent in (
        (counts.cached_tokens, counts.input_tokens),
        (counts.reasoning_tokens, counts.output_tokens),
    ):
        if detail is not None and parent is not None and detail > parent:
            raise ValueError("usage detail exceeds its parent count")
    total = usage.get("total_tokens")
    if total is not None and (type(total) is not int or total < 0):
        raise ValueError("invalid total")
    if (
        total is not None
        and counts.input_tokens is not None
        and counts.output_tokens is not None
        and total != counts.input_tokens + counts.output_tokens
    ):
        raise ValueError("inconsistent total")
    return {**counts.model_dump(), "total_tokens": total}


def _read_result(case: str, reply: dict) -> dict:
    choices = reply.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("expected one choice")
    choice = _object(choices[0])
    message = _object(choice.get("message"))
    if choice.get("finish_reason") != "stop" or message.get("role") != "assistant":
        raise ValueError("incomplete reply")
    content = message.get("content")
    if not isinstance(content, str) or message.get("tool_calls"):
        raise ValueError("unexpected response protocol")
    if case != "gui":
        expected = "OK" if case == "text" else "BLUE"
        if content.strip() != expected:
            raise ValueError("unexpected answer")
        return {"answer_matched": True}
    match = CLICK_BLOCK.fullmatch(content.strip())
    if match is None:
        raise ValueError("expected one Seed click")
    x, y = map(int, match.groups())
    # The blue square covers [24, 40) in each axis of the 64 px synthetic frame.
    if not all(24 <= round(v * 64 / 1000) < 40 for v in (x, y)):
        raise ValueError("click missed synthetic target")
    return {"action": "click", "coordinate_space": "normalized_1000", "x": x, "y": y}


def run_offline(case: str, *, complete: Completion | None = None) -> dict:
    """Replay one known case. Expose only validated results and numeric usage."""
    if case not in CASES:
        raise ValueError("unknown smoke case")
    receipt: dict[str, Any] = {"case": case, "mode": "replay", "route": CHAT_PATH}
    started = perf_counter()
    try:
        request = _build_request(case)
        parts = request["messages"][-1]["content"]
        receipt["input_types"] = (
            ["text"] if isinstance(parts, str) else [part["type"] for part in parts]
        )
        client = fixture_completion if complete is None else complete
        reply = _object(client(CHAT_PATH, request))
        result = _read_result(case, reply)
        usage = _read_usage(reply.get("usage"))
    except (ValueError, KeyError, OSError):
        # Parser, schema and file exceptions can contain raw input or local paths.
        receipt.update(status="OFFLINE_FAIL", reason="invalid_replay")
    else:
        receipt.update(status="OFFLINE_PASS", result=result, usage=usage)
    receipt["replay_ms"] = round((perf_counter() - started) * 1000, 3)
    return receipt


class _SmokeParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        """Keep arbitrary command-line values out of diagnostic output."""
        self.exit(2, "Invalid arguments. Use --help for the supported cases.\n")


def main(argv: list[str] | None = None, *, live_check: LiveCheck = LiveCheck()) -> int:
    """Emit one JSON receipt per replay, or a blocked live preflight (exit 2)."""
    parser = _SmokeParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("case", nargs="?", choices=("all", *CASES), default="all")
    parser.add_argument("--live", action="store_true", help="report the live blocker")
    args = parser.parse_args(argv)
    if args.live:
        print(json.dumps({"status": "BLOCKED", "reason": live_check.blocker()}))
        return 2
    cases = CASES if args.case == "all" else (args.case,)
    receipts = [run_offline(case) for case in cases]
    for receipt in receipts:
        print(json.dumps(receipt))
    return int(any(r["status"] != "OFFLINE_PASS" for r in receipts))


if __name__ == "__main__":
    raise SystemExit(main())
