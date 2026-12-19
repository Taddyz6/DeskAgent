"""Exercise the Phase 0 entry point with synthetic Chat Completions only."""

import base64
import json
import os
import socket
import struct
import zlib
from dataclasses import replace
from unittest.mock import Mock

import pytest

from scripts import test_api as smoke


@pytest.fixture(autouse=True)
def forbid_external_io(monkeypatch):
    """Fail on the first DNS/socket attempt or Ark credential lookup."""
    network = Mock(side_effect=AssertionError("network attempted"))
    for name in ("getaddrinfo", "create_connection", "socket"):
        monkeypatch.setattr(socket, name, network)

    env_getitem = type(os.environ).__getitem__

    def guard_key(environ, key):
        if key == "ARK_API_KEY":
            pytest.fail("credential lookup attempted")
        return env_getitem(environ, key)

    monkeypatch.setattr(type(os.environ), "__getitem__", guard_key)
    yield
    network.assert_not_called()


def test_default_cli_reports_three_offline_receipts(capsys):
    assert smoke.main([]) == 0
    receipts = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["case"] for r in receipts] == ["text", "image", "gui"]
    for receipt in receipts:
        assert receipt["status"] == "OFFLINE_PASS"
        assert receipt["replay_ms"] >= 0
    assert receipts[2]["result"] == {
        "action": "click",
        "coordinate_space": "normalized_1000",
        "x": 500,
        "y": 500,
    }
    assert receipts[2]["usage"] == {
        "input_tokens": 1300,
        "output_tokens": 50,
        "cached_tokens": 0,
        "reasoning_tokens": 10,
        "total_tokens": 1350,
    }


@pytest.mark.parametrize("case", ["text", "image", "gui"])
def test_requests_use_chat_and_only_synthetic_inputs(case):
    recorder = Mock(wraps=smoke.fixture_completion)
    receipt = smoke.run_offline(case, complete=recorder)
    assert receipt["status"] == "OFFLINE_PASS"
    recorder.assert_called_once()
    route, body = recorder.call_args.args
    assert route == "/api/v3/chat/completions"
    assert body["model"] == "fixture-only"
    assert "tools" not in body
    messages = body["messages"]
    assert messages[-1]["role"] == "user"
    content = messages[-1]["content"]
    if case == "text":
        assert content == "Reply with exactly OK."
        return
    assert [part["type"] for part in content] == ["text", "image_url"]
    expected_instruction = {
        "image": "What colour is the centre square? Reply in uppercase English.",
        "gui": "Click the centre of the blue square.",
    }
    assert content[0]["text"] == expected_instruction[case]
    url = content[1]["image_url"]["url"]
    header, encoded = url.split(",", 1)
    assert header == "data:image/png;base64"
    png = base64.b64decode(encoded, validate=True)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", png[16:24]) == (64, 64)
    # The checked-in RGB8 PNG has one IDAT, unfiltered rows and a blue centre.
    start = png.index(b"IDAT")
    size = int.from_bytes(png[start - 4 : start], "big")
    pixels = zlib.decompress(png[start + 4 : start + 4 + size])
    centre = 32 * (1 + 64 * 3) + 1 + 32 * 3
    assert pixels[centre : centre + 3] == b"\x00\x00\xff"
    if case == "gui":
        assert messages[0]["role"] == "system"
        system = messages[0]["content"]
        assert "integers from 0 to 999 relative to the whole image" in system
        assert '<seed:tool_call><function name="click">' in system


def test_unknown_usage_stays_null_and_zero_is_preserved():
    result = smoke.run_offline("text")
    assert result["usage"]["output_tokens"] == 1
    assert result["usage"]["reasoning_tokens"] is None
    assert result["usage"]["cached_tokens"] is None
    assert all(v is None for v in smoke.run_offline("image")["usage"].values())


def test_redaction_omits_untrusted_envelope_and_error(capsys, monkeypatch):
    secret = "private-canary-42"
    original = smoke.fixture_completion

    def injected(route, body):
        reply = original(route, body)
        reply.update({"id": secret, "model": secret, "extra": secret})
        reply["choices"][0]["message"]["reasoning_content"] = secret
        reply["usage"]["prompt_tokens_details"] = {"other": secret}
        return reply

    monkeypatch.setattr(smoke, "fixture_completion", injected)
    assert smoke.main(["text"]) == 0
    out, err = capsys.readouterr()
    assert secret not in out + err
    assert "Reply with" not in out
    monkeypatch.setattr(smoke, "fixture_completion", Mock(side_effect=OSError(secret)))
    assert smoke.main(["gui"]) == 1
    out, err = capsys.readouterr()
    assert json.loads(out)["status"] == "OFFLINE_FAIL"
    assert secret not in out + err
    assert "base64" not in out + err


def test_invalid_text_answer_fails_without_logging_content():
    def unexpected(route, body):
        reply = smoke.fixture_completion(route, body)
        reply["choices"][0]["message"]["content"] = "private reply"
        return reply

    receipt = smoke.run_offline("image", complete=unexpected)
    assert receipt["status"] == "OFFLINE_FAIL"
    assert "private reply" not in json.dumps(receipt)


@pytest.mark.parametrize(
    ("point", "repeat"),
    [("500 500", 2), ("1000 500", 1), ("-1 500", 1), ("0 0", 1), ("500.5 500", 1)],
    ids=["multiple_clicks", "upper_bound", "negative", "missed_target", "fraction"],
)
def test_gui_requires_one_integer_click_in_target(point, repeat):
    def malformed(route, body):
        reply = smoke.fixture_completion(route, body)
        message = reply["choices"][0]["message"]
        message["content"] = message["content"].replace("500 500", point) * repeat
        return reply

    receipt = smoke.run_offline("gui", complete=malformed)
    assert receipt["status"] == "OFFLINE_FAIL"
    assert "result" not in receipt


@pytest.mark.parametrize(
    ("field_path", "value"),
    [
        (("choices",), []),
        (("choices", 0, "finish_reason"), "length"),
        (("choices", 0, "message", "tool_calls"), [{"type": "function"}]),
        (("choices", 0, "message", "content"), "private-canary-42"),
        (("usage", "completion_tokens"), True),
        (("usage", "prompt_tokens_details"), []),
        (("usage", "total_tokens"), 0),
        (("usage", "prompt_tokens_details", "cached_tokens"), 1301),
        (("usage", "completion_tokens_details", "reasoning_tokens"), 51),
    ],
)
def test_bad_provider_reply_fails_closed(field_path, value):
    def malformed(route, body):
        reply = smoke.fixture_completion(route, body)
        parent = reply
        for key in field_path[:-1]:
            parent = parent[key]
        parent[field_path[-1]] = value
        return reply

    receipt = smoke.run_offline("gui", complete=malformed)
    assert receipt["status"] == "OFFLINE_FAIL"
    assert "result" not in receipt
    assert "private-canary-42" not in json.dumps(receipt)


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"authorized": False}, "not_authorized"),
        ({"key_available": False}, "missing_key"),
        ({"output_fen_per_million": None}, "missing_price"),
        ({"input_token_bound": None}, "missing_token_bound"),
        ({"budget_fen": None}, "missing_budget"),
        ({"budget_fen": 0}, "over_budget"),
        # 10,000 * 60 + 1,000 * 400 = 1,000,000, exactly one fen.
        ({}, "live_unavailable"),
        ({"input_token_bound": 10_001}, "over_budget"),
    ],
)
def test_live_preflight_blocks_before_any_transport(
    overrides, reason, monkeypatch, capsys
):
    check = smoke.LiveCheck(
        authorized=True,
        key_available=True,
        input_fen_per_million=60,
        output_fen_per_million=400,
        input_token_bound=10_000,
        output_token_bound=1_000,
        budget_fen=1,
    )
    fake = Mock(side_effect=AssertionError("replay must not stand in for live"))
    monkeypatch.setattr(smoke, "fixture_completion", fake)
    assert smoke.main(["--live", "gui"], live_check=replace(check, **overrides)) == 2
    receipt = json.loads(capsys.readouterr().out)
    assert (receipt["status"], receipt["reason"]) == ("BLOCKED", reason)
    fake.assert_not_called()


@pytest.mark.parametrize(
    "replacement_url",
    [None, "data:image/png;base64,???", "data:image/png;base64,QUJD"],
    ids=["missing_image", "invalid_base64", "different_bytes"],
)
def test_gui_replay_rejects_missing_or_corrupt_image(replacement_url):
    def replay_damaged_request(route, body):
        parts = body["messages"][-1]["content"]
        if replacement_url is None:
            parts.pop()
        else:
            parts[1]["image_url"]["url"] = replacement_url
        return smoke.fixture_completion(route, body)

    receipt = smoke.run_offline("gui", complete=replay_damaged_request)
    assert receipt["status"] == "OFFLINE_FAIL"


@pytest.mark.parametrize(
    ("case", "role"),
    [("text", "user"), ("image", "user"), ("gui", "user"), ("gui", "system")],
)
def test_fixture_rejects_unrelated_nonempty_prompt(case, role):
    def change_prompt(route, body):
        message = next(m for m in body["messages"] if m["role"] == role)
        if isinstance(message["content"], str):
            message["content"] = "Reply with STOP."
        else:
            message["content"][0]["text"] = "Click outside the blue square."
        return smoke.fixture_completion(route, body)

    receipt = smoke.run_offline(case, complete=change_prompt)
    assert receipt["status"] == "OFFLINE_FAIL"
    assert "result" not in receipt


@pytest.mark.parametrize("parent_known", [True, False])
def test_usage_details_can_equal_parent_or_survive_unknown_parent(parent_known):
    def partial_usage(route, body):
        reply = smoke.fixture_completion(route, body)
        usage = reply["usage"]
        usage["prompt_tokens_details"]["cached_tokens"] = 1300
        usage["completion_tokens_details"]["reasoning_tokens"] = 50
        if not parent_known:
            del usage["prompt_tokens"]
            del usage["completion_tokens"]
        return reply

    receipt = smoke.run_offline("gui", complete=partial_usage)
    assert receipt["status"] == "OFFLINE_PASS"
    usage = receipt["usage"]
    assert usage["input_tokens"] == (1300 if parent_known else None)
    assert usage["output_tokens"] == (50 if parent_known else None)
    assert (usage["cached_tokens"], usage["reasoning_tokens"]) == (1300, 50)


def test_unrecognized_cli_arguments_do_not_echo_values(capsys):
    with pytest.raises(SystemExit) as exc:
        smoke.main(["--key", "private-canary-42"])
    assert exc.value.code == 2
    out, err = capsys.readouterr()
    assert "private-canary-42" not in out + err
