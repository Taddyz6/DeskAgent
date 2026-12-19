"""Offline model-port checks using the P0 synthetic PNG and Chat receipt."""

import base64
import json
import os
import socket
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from math import inf, nextafter
from threading import Event, Lock
from unittest.mock import Mock

import pytest
from PIL import Image

from deskagent.models.base import UploadGrant
from deskagent.models.budget import RequestBudget
from deskagent.models.doubao import DoubaoGUIModel
from deskagent.models.mock import MockGUIModel
from deskagent.ports import GUIModel
from deskagent.schemas import Action, ModelResponse, Observation, TaskState
from deskagent.schemas.action import Point
from deskagent.schemas.observation import CaptureTransform, LogicalBounds, PixelCrop
from deskagent.schemas.task import TokenUsage
from scripts import test_api as smoke

PNG = base64.b64decode((smoke.FIXTURES / "blue_square.png.b64").read_text())
GUI = json.loads((smoke.FIXTURES / "gui.json").read_text())
CONTENT = GUI["choices"][0]["message"]["content"]
USAGE = TokenUsage(
    input_tokens=1300, output_tokens=50, cached_tokens=0, reasoning_tokens=10
)
FRAME = Observation(
    frame_id="frame-1",
    image_ref="opaque",
    display_id="synthetic",
    pixel_width=64,
    pixel_height=64,
    logical_width=32,
    logical_height=32,
    origin_x=-50,
    origin_y=5,
    captured_at=0,
    capture_ms=1,
    active_app="private-canary",
    window_id="private-window",
)
TASK = TaskState(
    task_id="task-1",
    instruction=smoke.GUI_PROMPT,
    success_condition="Blue selected",
    active_app="private-canary",
    errors=("private-error",),
)


@pytest.fixture(autouse=True)
def forbid_external_io(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("unexpected network access")

    for name in ("socket", "getaddrinfo", "create_connection"):
        monkeypatch.setattr(socket, name, deny)
    original = type(os.environ).__getitem__

    def guard(environ, key):
        if key == "ARK_API_KEY":
            pytest.fail("credential lookup attempted")
        return original(environ, key)

    monkeypatch.setattr(type(os.environ), "__getitem__", guard)


def _budget(budget_type=RequestBudget, **changes):
    # Synthetic prices. The full input and output bounds total exactly one fen.
    limits = dict(
        max_attempts=4,
        limit_fen=4,
        input_token_bound=10_000,
        output_token_bound=1_000,
        input_fen_per_million=60,
        output_fen_per_million=400,
    )
    return budget_type(**(limits | changes))


def test_reservations_are_atomic_across_competing_calls():
    budget = _budget(limit_fen=1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(budget.reserve, ("a", "b", "c", "d")))
    assert results.count(None) == 3
    assert budget.attempts == 0 and budget.history == ()
    assert budget.reserved_microfen == 1_000_000


@pytest.mark.parametrize(
    "changes",
    [
        {"input_token_bound": 0},
        {"output_token_bound": -1},
        {"input_fen_per_million": None},
        {"output_fen_per_million": False},
        {"limit_fen": -1},
        {"max_attempts": 1.5},
    ],
)
def test_invalid_budget_cannot_authorize_a_request(changes):
    with pytest.raises(ValueError):
        _budget(**changes)


def _parse(
    content: str,
    *,
    observation: Observation,
    action_id: str,
    target: str,
    expected_effect: str,
) -> Action:
    """Recognize only the exact P0 receipt, leaving real parsing to P2-PARSER."""
    if content != CONTENT:
        raise ValueError("unexpected fixture")
    return Action.model_validate(
        dict(
            action="click",
            action_id=action_id,
            frame_id=observation.frame_id,
            parameters={"x": 32, "y": 32},
            coordinate_space="model_pixels",
            target=target,
            expected_effect=expected_effect,
        )
    )


def _grant(**changes):
    return replace(
        UploadGrant(
            observation=FRAME,
            region=LogicalBounds(x=-50, y=5, width=32, height=32),
            instruction=TASK.instruction,
            png_sha256=smoke.PNG_SHA256,
            redacted=True,
        ),
        **changes,
    )


def _model(kind="ark", **changes) -> MockGUIModel | DoubaoGUIModel:
    args = dict(
        model_id="fixture-only",
        budget=_budget(),
        enabled=True,
        current_grant=_grant,
        resolve_image=lambda ref: PNG,
        parse_action=_parse,
        timeout_s=0.5,
    )
    if kind == "mock":
        args.update(content=CONTENT, usage=USAGE)
        return MockGUIModel(**(args | changes))
    args.update(transport=_replay, system_prompt=smoke.CLICK_PROMPT)
    return DoubaoGUIModel(**(args | changes))


def _replay(route, body, *, timeout_s):
    assert timeout_s == 0.5
    assert set(body) == {"model", "messages", "stream"}
    assert "private" not in json.dumps(body)
    return smoke.fixture_completion(route, body)


@pytest.mark.parametrize("kind", ["mock", "ark"])
def test_same_port_returns_local_action_and_raw_screenshot_point(kind):
    budget = _budget()
    model: GUIModel = _model(kind, budget=budget)
    first = model.predict_action(TASK, FRAME)
    second = model.predict_action(TASK, FRAME)
    assert isinstance(first, ModelResponse)
    assert first.task_id == TASK.task_id and first.frame_id == FRAME.frame_id
    assert first.model_id == "fixture-only" and first.raw_output_ref is None
    assert first.usage == USAGE and first.latency_ms >= 0
    assert first.error is None and first.action is not None
    click = first.action.root
    assert click.frame_id == FRAME.frame_id and click.action == "click"
    assert click.target == TASK.instruction
    assert click.expected_effect == TASK.success_condition
    assert first.request_id != second.request_id
    assert click.action_id != second.action.root.action_id
    assert model.locate_element(FRAME, TASK.instruction) == Point(x=32, y=32)
    assert budget.attempts == 3 and budget.history[-1].usage == USAGE


@pytest.mark.parametrize("kind", ["mock", "ark"])
@pytest.mark.parametrize(
    "change, expected",
    [
        ({"enabled": False}, "disabled"),
        ({"current_grant": lambda: None}, "not_authorized"),
        ({"current_grant": lambda: _grant(redacted=False)}, "privacy_denied"),
        ({"current_grant": lambda: _grant(instruction="other")}, "privacy_denied"),
        ({"resolve_image": lambda ref: PNG + b"private"}, "privacy_denied"),
        (
            {
                "current_grant": lambda: _grant(
                    region=LogicalBounds(x=-50, y=5, width=31, height=32)
                )
            },
            "outside_region",
        ),
        (
            {
                "current_grant": lambda: _grant(
                    observation=FRAME.model_copy(update={"window_id": "other"})
                )
            },
            "stale_frame",
        ),
    ],
)
def test_denials_do_not_invoke_transport_or_parser(kind, change, expected):
    send, parse = Mock(), Mock()
    budget = _budget()
    if kind == "ark":
        change = {**change, "transport": send}
    model = _model(kind, parse_action=parse, budget=budget, **change)
    result = model.predict_action(TASK, FRAME)
    assert result.error == expected and result.action is None
    assert model.locate_element(FRAME, TASK.instruction) is None
    assert budget.attempts == 0
    if kind == "ark":
        send.assert_not_called()
    parse.assert_not_called()


@pytest.mark.parametrize(
    "changes",
    [
        {"limit_fen": 0},
        {"max_attempts": 0},
        {"limit_fen": 1, "input_token_bound": 10_001},
    ],
)
def test_empty_or_fractionally_insufficient_budget_sends_nothing(changes):
    send = Mock()
    model = _model(transport=send, budget=_budget(**changes))
    assert model.predict_action(TASK, FRAME).error == "budget_exhausted"
    assert model.locate_element(FRAME, TASK.instruction) is None
    send.assert_not_called()


@pytest.mark.parametrize("kind", ["mock", "ark"])
def test_parser_failure_is_sanitized_and_charged_once(kind):
    parse = Mock(side_effect=ValueError("private-canary"))
    model = _model(kind, parse_action=parse, max_retries=2)
    result = model.predict_action(TASK, FRAME)
    assert result.error == "invalid_action" and result.action is None
    assert result.usage == USAGE
    assert "private-canary" not in result.model_dump_json()
    assert model.budget.attempts == 1
    assert model.budget.history[0].error == "invalid_action"


def test_retries_are_counted_and_share_allowance_with_location():
    transport = Mock(side_effect=[TimeoutError(), GUI])
    model = _model(transport=transport, budget=_budget(limit_fen=2), max_retries=1)
    result = model.predict_action(TASK, FRAME)
    assert result.action and result.usage == USAGE
    first, second = model.budget.history
    assert first.request_id == second.request_id == result.request_id
    assert first.error == "timeout" and first.usage is None
    assert second.error is None and second.usage == USAGE
    assert model.budget.reserved_microfen == 2_000_000
    assert model.locate_element(FRAME, TASK.instruction) is None
    assert transport.call_count == 2


@pytest.mark.parametrize(
    "revoke,limit,code,calls",
    [
        (True, 2, "not_authorized", 1),
        (False, 1, "budget_exhausted", 1),
        (False, 2, "timeout", 2),
    ],
)
def test_retry_stops_at_revocation_budget_or_retry_limit(revoke, limit, code, calls):
    send = Mock(side_effect=TimeoutError("private-canary"))

    def grant():
        return None if revoke and send.called else _grant()

    model = _model(
        transport=send,
        budget=_budget(max_attempts=limit),
        current_grant=grant,
        max_retries=1,
    )
    response = model.predict_action(TASK, FRAME)
    assert response.error == code and response.usage is None
    assert send.call_count == model.budget.attempts == calls
    assert "private" not in repr(model.budget.history)


def _with_message(**changes):
    choice = GUI["choices"][0]
    message = choice["message"] | changes
    return {**GUI, "choices": [{**choice, "message": message}]}


@pytest.mark.parametrize(
    "reply",
    [
        None,
        [],
        {},
        {**GUI, "error": {"code": "private"}},
        {**GUI, "model": "unapproved"},
        {**GUI, "choices": []},
        {**GUI, "choices": GUI["choices"] * 2},
        {**GUI, "choices": [{**GUI["choices"][0], "finish_reason": "length"}]},
        _with_message(content=" "),
        _with_message(role="user"),
        _with_message(content=[CONTENT]),
        _with_message(tool_calls=[{}]),
        _with_message(function_call={}),
        _with_message(refusal="blocked"),
    ],
)
def test_invalid_envelope_never_reaches_parser(reply):
    parser = Mock()
    model = _model(
        transport=Mock(return_value=reply), parse_action=parser, max_retries=1
    )
    result = model.predict_action(TASK, FRAME)
    assert result.action is None and result.error == "invalid_response"
    parser.assert_not_called()
    assert model.budget.attempts == 1


@pytest.mark.parametrize(
    "usage",
    [
        False,
        {"prompt_tokens": True},
        {"completion_tokens": "10"},
        {"completion_tokens": -1},
        {"prompt_tokens_details": []},
        {"prompt_tokens": 0, "prompt_tokens_details": {"cached_tokens": 1}},
        {"completion_tokens": 1, "completion_tokens_details": {"reasoning_tokens": 2}},
        {"total_tokens": False},
        {**GUI["usage"], "total_tokens": 1351},
    ],
)
def test_invalid_usage_rejects_the_response(usage):
    model = _model(transport=Mock(return_value={**GUI, "usage": usage}))
    response = model.predict_action(TASK, FRAME)
    assert response.error == "invalid_response" and response.usage is None


def test_absent_usage_and_partial_counts_are_distinct_from_zero():
    missing = {k: v for k, v in GUI.items() if k != "usage"}
    partial = {
        **missing,
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens_details": {"reasoning_tokens": 4},
        },
    }
    model = _model(
        transport=Mock(side_effect=[missing, {**missing, "usage": None}, partial])
    )
    for _ in range(2):
        result = model.predict_action(TASK, FRAME)
        assert result.action and result.usage is None
    assert model.predict_action(TASK, FRAME).usage == TokenUsage(
        input_tokens=0, reasoning_tokens=4
    )
    assert model.budget.reserved_microfen == 3_000_000


@pytest.mark.parametrize(
    "config",
    [
        {"timeout_s": 0},
        {"timeout_s": float("nan")},
        {"timeout_s": float("inf")},
        {"max_retries": -1},
        {"max_retries": True},
        {"max_retries": 1000},
    ],
)
def test_timeout_and_retry_bounds_are_validated(config):
    with pytest.raises(ValueError):
        _model(**config)


def test_late_completion_is_not_parsed_as_success(monkeypatch):
    now = [0.0]
    monkeypatch.setattr("deskagent.models.base.perf_counter", lambda: now[0])

    def delayed_reply(*args, **kwargs):
        now[0] += 0.75
        return GUI

    model = _model(transport=delayed_reply, clock=lambda: now[0])
    result = model.predict_action(TASK, FRAME)
    assert result.error == "timeout" and result.latency_ms == 750
    assert result.usage == USAGE and model.budget.history[0].latency_ms == 750


@pytest.mark.parametrize("revoke", [False, True])
def test_slow_final_probe_is_not_a_transport_timeout(monkeypatch, revoke):
    now = 0.0
    probes = 0
    send = Mock(return_value=GUI)
    monkeypatch.setattr("deskagent.models.base.perf_counter", lambda: now)

    def probe():
        nonlocal probes, now
        probes += 1
        if probes == 3:
            now += 1
            if revoke:
                return None
        return _grant()

    def clock():
        # No injectable host callback may run in the final dispatch gap.
        assert probes != 3 or send.called or revoke
        return now

    model = _model(current_grant=probe, transport=send, clock=clock, max_retries=1)
    result = model.predict_action(TASK, FRAME)
    assert result.latency_ms == 1000
    if revoke:
        assert result.error == "not_authorized"
        assert model.budget.attempts == model.budget.reserved_microfen == 0
        send.assert_not_called()
    else:
        assert result.action and result.error is None
        assert send.call_count == model.budget.attempts == 1
        assert model.budget.reserved_microfen == 1_000_000
        assert model.budget.history[0].latency_ms == 0


def test_late_transport_retry_charges_both_dispatches(monkeypatch):
    now = 0.0
    monkeypatch.setattr("deskagent.models.base.perf_counter", lambda: now)

    def transport(route, body, *, timeout_s):
        nonlocal now
        now += 0.75 if now == 0 else 0.125
        return _replay(route, body, timeout_s=timeout_s)

    model = _model(transport=transport, clock=lambda: now, max_retries=1)
    result = model.predict_action(TASK, FRAME)
    assert result.action and result.latency_ms == 875
    assert model.budget.reserved_microfen == 2_000_000
    assert [(entry.error, entry.latency_ms) for entry in model.budget.history] == [
        ("timeout", 750),
        (None, 125),
    ]


def test_resolver_cannot_reuse_a_revoked_approval():
    granted = _grant()

    def resolve(ref):
        nonlocal granted
        assert ref == FRAME.image_ref
        granted = None
        return PNG

    send = Mock(return_value=GUI)
    model = _model(transport=send, current_grant=lambda: granted, resolve_image=resolve)
    assert model.predict_action(TASK, FRAME).error == "not_authorized"
    assert model.budget.attempts == 0
    send.assert_not_called()


def test_rounding_cannot_extend_the_approved_region():
    frame = FRAME.model_copy(
        update={"logical_width": nextafter(32, inf), "origin_x": 50.0}
    )
    region = LogicalBounds(x=50, y=5, width=32, height=32)
    send = Mock(return_value=GUI)
    model = _model(
        transport=send, current_grant=lambda: _grant(observation=frame, region=region)
    )
    assert model.predict_action(TASK, frame).error == "outside_region"
    send.assert_not_called()


@pytest.mark.parametrize(
    "bound", [{"input_token_bound": 1299}, {"output_token_bound": 49}]
)
def test_observed_tokens_exceeding_assumptions_stop_the_budget(bound):
    transport = Mock(return_value=GUI)
    model = _model(transport=transport, budget=_budget(**bound), max_retries=2)
    result = model.predict_action(TASK, FRAME)
    assert result.error == "usage_exceeded" and result.usage == USAGE
    assert model.budget.history[0].usage == USAGE
    assert model.locate_element(FRAME, TASK.instruction) is None
    assert transport.call_count == 1


@pytest.mark.parametrize(
    "input_name,code,count",
    [
        ("current_grant", "privacy_denied", 0),
        ("resolve_image", "privacy_denied", 0),
        ("transport", "transport_error", 1),
        ("parse_action", "invalid_action", 1),
    ],
)
def test_runtime_failures_are_classified_without_leaking_text(input_name, code, count):
    failure = Mock(side_effect=RuntimeError("private-canary"))
    model = _model(max_retries=1, **{input_name: failure})
    result = model.predict_action(TASK, FRAME)
    assert result.error == code and result.action is None
    assert model.budget.attempts == count
    assert all(item.error == code for item in model.budget.history)
    assert "private" not in result.model_dump_json() + repr(model.budget.history)


def test_malformed_choice_preserves_verified_usage():
    model = _model(transport=Mock(return_value={**GUI, "choices": [None]}))
    result = model.predict_action(TASK, FRAME)
    assert result.error == "invalid_response" and result.usage == USAGE


def test_retry_rechecks_the_reviewed_image_before_resending():
    send = Mock(side_effect=ConnectionError("private-canary"))
    model = _model(
        transport=send, resolve_image=Mock(side_effect=[PNG, b"changed"]), max_retries=2
    )
    result = model.predict_action(TASK, FRAME)
    assert result.error == "privacy_denied"
    assert model.budget.history[0].error == "connection_error"
    assert send.call_count == 1


def _parser_returning(**changes):
    def parse(content, **kwargs):
        fields = _parse(content, **kwargs).model_dump()
        fields.update(changes)
        if fields["coordinate_space"] is None:
            del fields["coordinate_space"]
        return Action.model_validate(fields)

    return parse


@pytest.mark.parametrize("changes", [{"frame_id": "other"}, {"action_id": "foreign"}])
def test_wrong_frame_or_action_id_is_rejected(changes):
    model = _model(parse_action=_parser_returning(**changes))
    assert model.predict_action(TASK, FRAME).error == "invalid_action"
    assert model.locate_element(FRAME, TASK.instruction) is None


@pytest.mark.parametrize(
    "space,x,y,expected",
    [
        ("normalized_1000", 500, 500, (100, 50)),
        ("model_pixels", 8, 16, (40, 30)),
        ("screenshot_pixels", 159, 69, (159, 69)),
        ("model_pixels", 7, 32, None),
        ("model_pixels", 56, 32, None),
        ("model_pixels", 32, 15, None),
        ("model_pixels", 32, 48, None),
        ("screenshot_pixels", 39, 32, None),
        ("screenshot_pixels", 160, 32, None),
        ("desktop_logical", 50, 40, None),
    ],
)
def test_location_undoes_padding_resize_and_crop_once(space, x, y, expected):
    # Synthetic geometry reuses the 64x64 PNG as the final padded model image.
    transform = CaptureTransform(
        crop=PixelCrop(x=40, y=30, width=120, height=40),
        model_width=64,
        model_height=64,
        pad_left=8,
        pad_right=8,
        pad_top=16,
        pad_bottom=16,
    )
    frame = FRAME.model_copy(
        update={
            "pixel_width": 200,
            "pixel_height": 100,
            "capture_transform": transform,
        }
    )
    model = _model(
        current_grant=lambda: _grant(observation=frame),
        parse_action=_parser_returning(
            coordinate_space=space, parameters={"x": x, "y": y}
        ),
    )
    got = model.locate_element(frame, TASK.instruction)
    assert got == (None if expected is None else Point(x=expected[0], y=expected[1]))


@pytest.mark.parametrize("x", [999, 500.5])
def test_invalid_mode_one_click_is_rejected_for_both_ports(x):
    model = _model(
        parse_action=_parser_returning(
            parameters={"x": x, "y": 500}, coordinate_space="normalized_1000"
        )
    )
    assert model.predict_action(TASK, FRAME).error == "invalid_action"
    assert model.locate_element(FRAME, TASK.instruction) is None


def test_non_click_action_is_never_a_location():
    model = _model(
        parse_action=_parser_returning(
            action="wait",
            parameters={"seconds": 1},
            coordinate_space=None,
        )
    )
    assert model.predict_action(TASK, FRAME).action.root.action == "wait"
    assert model.locate_element(FRAME, TASK.instruction) is None


def test_reply_after_frame_change_preserves_cost_without_emitting_action():
    send = Mock(return_value=GUI)
    parser = Mock(wraps=_parse)
    model = _model(
        current_grant=lambda: None if send.called else _grant(),
        transport=send,
        parse_action=parser,
        max_retries=1,
    )
    result = model.predict_action(TASK, FRAME)
    assert result.action is None and result.error == "not_authorized"
    assert result.usage == USAGE and model.budget.attempts == 1
    parser.assert_not_called()


@pytest.mark.parametrize(
    "usage",
    [
        {"total_tokens": 11_001},
        {"total_tokens": 1002, "prompt_tokens": 1},
        {"total_tokens": 10_002, "completion_tokens": 1},
    ],
)
def test_reported_total_can_disprove_bounds_without_imputing_unknowns(usage):
    send = Mock(return_value={**GUI, "usage": usage})
    model = _model(transport=send)
    result = model.predict_action(TASK, FRAME)
    assert result.error == "usage_exceeded"
    assert result.usage.input_tokens == usage.get("prompt_tokens")
    assert result.usage.output_tokens == usage.get("completion_tokens")
    assert model.locate_element(FRAME, TASK.instruction) is None
    assert send.call_count == 1


@pytest.mark.parametrize(
    "usage",
    [
        {"total_tokens": 5, "completion_tokens": 6},
        {
            "total_tokens": 7,
            "prompt_tokens": 5,
            "completion_tokens_details": {"reasoning_tokens": 3},
        },
    ],
)
def test_inconsistent_partial_usage_is_rejected(usage):
    model = _model(transport=Mock(return_value={**GUI, "usage": usage}))
    assert model.predict_action(TASK, FRAME).error == "invalid_response"


def test_provider_metadata_never_reaches_parser_or_receipts(capsys, caplog):
    reply = _with_message(reasoning_content="private-reasoning")
    reply["id"] = "private-request"
    model = _model(transport=Mock(return_value=reply))
    result = model.predict_action(TASK, FRAME)
    assert result.action and result.usage == USAGE
    assert "private" not in result.model_dump_json() + repr(model.budget.history)
    assert "private" not in caplog.text + str(capsys.readouterr())


@pytest.mark.parametrize("target", ["", "   ", "x" * 4097])
def test_invalid_location_target_does_not_resolve_image_or_send(target):
    send, resolve = Mock(), Mock()
    model = _model(transport=send, resolve_image=resolve)
    assert model.locate_element(FRAME, target) is None
    send.assert_not_called()
    resolve.assert_not_called()


def test_model_image_size_must_match_the_approved_frame():
    frame = FRAME.model_copy(update={"pixel_width": 65})
    send = Mock()
    model = _model(transport=send, current_grant=lambda: _grant(observation=frame))
    assert model.predict_action(TASK, frame).error == "privacy_denied"
    send.assert_not_called()


def test_nontext_system_prompt_is_never_serialized():
    send = Mock()
    with pytest.raises(ValueError):
        _model(transport=send, system_prompt=[{"extra": "private"}])
    send.assert_not_called()


@pytest.mark.parametrize("revoke_at", ["reserve", "encoding", "probe_failure"])
@pytest.mark.parametrize("prior_timeouts", [0, 1])
def test_last_grant_check_releases_only_unsent_attempts(
    monkeypatch, revoke_at, prior_timeouts
):
    waiting, resume = Event(), Event()
    send = Mock(side_effect=[TimeoutError()] * prior_timeouts + [GUI])
    revoked = False

    def current():
        if revoked and revoke_at == "probe_failure":
            raise RuntimeError("private-canary")
        return None if revoked else _grant()

    def pause():
        if send.call_count == prior_timeouts:
            waiting.set()
            assert resume.wait(5)

    class PausingBudget(RequestBudget):
        def reserve(self, request_id):
            ticket = super().reserve(request_id)
            if revoke_at != "encoding":
                pause()
            return ticket

    def encode(png):
        encoded = base64.b64encode(png)
        pause()
        return encoded

    if revoke_at == "encoding":
        monkeypatch.setattr("deskagent.models.doubao.b64encode", encode)
    budget = _budget(PausingBudget, limit_fen=prior_timeouts + 1)
    model = _model(current_grant=current, transport=send, budget=budget, max_retries=1)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(model.predict_action, TASK, FRAME)
        try:
            assert waiting.wait(5)
            revoked = True
        finally:
            resume.set()
        result = future.result(timeout=5)

    assert result.error == "not_authorized" and result.usage is None
    assert send.call_count == budget.attempts == prior_timeouts
    assert [a.error for a in budget.history] == ["timeout"] * prior_timeouts
    assert budget.reserved_microfen == prior_timeouts * 1_000_000
    # The released slot is reusable. Previously dispatched timeouts stay charged.
    revoked = False
    assert model.locate_element(FRAME, TASK.instruction) == Point(x=32, y=32)
    assert model.locate_element(FRAME, TASK.instruction) is None
    assert send.call_count == budget.attempts == prior_timeouts + 1


def test_unsent_reservation_cannot_bypass_concurrent_budget_stop():
    waiting, resume = Event(), Event()

    class PausingBudget(RequestBudget):
        def reserve(self, request_id):
            ticket = super().reserve(request_id)
            if not waiting.is_set():
                waiting.set()
                assert resume.wait(5)
            return ticket

    budget = _budget(PausingBudget, max_attempts=2, input_token_bound=1299)
    send = Mock(return_value=GUI)
    model = _model(budget=budget, transport=send)
    with ThreadPoolExecutor(max_workers=1) as pool:
        outstanding = pool.submit(model.predict_action, TASK, FRAME)
        try:
            assert waiting.wait(5)
            assert model.predict_action(TASK, FRAME).error == "usage_exceeded"
        finally:
            resume.set()
        assert outstanding.result(timeout=5).error == "budget_exhausted"
    assert budget.attempts == send.call_count == 1
    assert budget.history[0].error == "usage_exceeded"


@pytest.mark.parametrize(
    "patch,issue",
    [
        ({"error": {"code": "private-canary"}}, "provider_error"),
        ({"model": "private-model"}, "model_mismatch"),
        ({"choices": [None]}, "invalid_message"),
    ],
)
@pytest.mark.parametrize("over_limit", [False, True])
def test_rejected_reply_still_checks_usage_and_keeps_only_safe_attribution(
    patch, issue, over_limit
):
    counts = {"prompt_tokens": 10001, "completion_tokens": 5, "total_tokens": 10006}
    usage = TokenUsage(input_tokens=10001, output_tokens=5) if over_limit else USAGE
    reply = GUI | patch | {"usage": counts if over_limit else GUI["usage"]}
    send = Mock(side_effect=[reply, GUI])
    parser = Mock(wraps=_parse)
    model = _model(transport=send, parse_action=parser, max_retries=1)
    result = model.predict_action(TASK, FRAME)
    assert result.action is None and result.usage == usage
    assert result.error == ("usage_exceeded" if over_limit else "invalid_response")
    parser.assert_not_called()
    (entry,) = model.budget.history
    assert entry.error == result.error and entry.usage == usage
    assert entry.response_issue == issue
    assert "private" not in result.model_dump_json() + repr(entry)
    point = model.locate_element(FRAME, TASK.instruction)
    assert point == (None if over_limit else Point(x=32, y=32))
    assert send.call_count == model.budget.attempts == (1 if over_limit else 2)


@pytest.mark.parametrize(
    "usage",
    [
        TokenUsage(input_tokens=1, cached_tokens=2),
        TokenUsage(output_tokens=1, reasoning_tokens=2),
    ],
)
def test_mock_rejects_impossible_token_details_like_chat(usage):
    parser = Mock(wraps=_parse)
    model = _model("mock", usage=usage, parse_action=parser, max_retries=1)
    result = model.predict_action(TASK, FRAME)
    assert result.error == "invalid_response" and result.usage is None
    assert model.budget.attempts == 1 and model.budget.history[0].usage is None
    parser.assert_not_called()


def _chunk(kind, payload):
    return (
        len(payload).to_bytes(4, "big")
        + kind
        + payload
        + zlib.crc32(kind + payload).to_bytes(4, "big")
    )


def _synthetic_png(*, animated=False):
    with BytesIO() as buffer:
        with Image.new("RGB", (64, 64), "white") as image:
            image.putpixel((10, 20), (0, 0, 255))
            if animated:
                with Image.new("RGB", (64, 64), "green") as second:
                    image.save(buffer, "PNG", save_all=True, append_images=[second])
            else:
                image.save(buffer, "PNG")
        return buffer.getvalue()


def _with_png(png, transport):
    grant = _grant(png_sha256=sha256(png).hexdigest())
    return _model(
        current_grant=lambda: grant,
        resolve_image=lambda ref: png,
        transport=transport,
    )


# The P0 fixture has exactly one 13-byte IHDR, one IDAT and an empty IEND.
HEADER, PIXELS, END = PNG[:33], PNG[41:-16], PNG[-12:]


@pytest.mark.parametrize(
    "png",
    [
        pytest.param(
            PNG[:-12] + _chunk(b"tEXt", b"key\x00private") + END, id="late-text"
        ),
        pytest.param(PNG + b"private", id="trailing-data"),
        pytest.param(
            HEADER + _chunk(b"IDAT", bytes(len(PIXELS))) + END, id="bad-pixels"
        ),
        pytest.param(HEADER + _chunk(b"IDAT", PIXELS[:-1]) + END, id="truncated-zlib"),
        pytest.param(
            HEADER + _chunk(b"IDAT", PIXELS + b"private") + END, id="extra-zlib-data"
        ),
        pytest.param(PNG[:-12] + _chunk(b"IDAT", PIXELS) + END, id="second-stream"),
        pytest.param(PNG[:-1] + b"\x00", id="bad-end-crc"),
        pytest.param(PNG[:-12], id="no-end"),
        pytest.param(_synthetic_png(animated=True), id="animated"),
    ],
)
def test_matching_digest_does_not_admit_extra_or_corrupt_png_data(png):
    send = Mock(return_value=GUI)
    model = _with_png(png, send)
    result = model.predict_action(TASK, FRAME)
    assert result.error == "privacy_denied" and result.action is None
    assert model.locate_element(FRAME, TASK.instruction) is None
    assert model.budget.attempts == model.budget.reserved_microfen == 0
    send.assert_not_called()


@pytest.mark.parametrize(
    "png",
    [
        pytest.param(PNG, id="p0"),
        pytest.param(_synthetic_png(), id="fresh"),
        pytest.param(
            HEADER + _chunk(b"IDAT", PIXELS[:8]) + _chunk(b"IDAT", PIXELS[8:]) + END,
            id="split-idat",
        ),
    ],
)
def test_single_frame_png_is_sent_byte_for_byte(png):
    send = Mock(return_value=GUI)
    model = _with_png(png, send)
    assert model.predict_action(TASK, FRAME).action is not None
    parts = send.call_args.args[1]["messages"][1]["content"]
    url = parts[1]["image_url"]["url"]
    assert base64.b64decode(url.split(",", 1)[1], validate=True) == png
    assert send.call_count == 1


@pytest.mark.parametrize("revoke", [False, True])
def test_dispatch_lock_wait_rechecks_grant_without_spending_timeout(
    monkeypatch, revoke
):
    # Signal the exact wait, without relying on sleeps or which thread runs first.
    now = 0.0
    monkeypatch.setattr("deskagent.models.base.perf_counter", lambda: now)
    ready, contended = Event(), Event()

    class ObservableLock:
        def __init__(self):
            self.lock = Lock()

        def acquire(self, blocking=True):
            if self.lock.locked():
                contended.set()
            return self.lock.acquire(blocking)

        def release(self):
            self.lock.release()

        def __enter__(self):
            self.acquire()
            return self

        def __exit__(self, *args):
            self.release()

    class SignalingBudget(RequestBudget):
        def reserve(self, request_id):
            ticket = super().reserve(request_id)
            ready.set()
            assert locked.wait(5)
            return ticket

    locked = Event()
    grant = _grant()
    budget = _budget(SignalingBudget)
    lock = ObservableLock()
    budget._lock = lock
    transport = Mock(return_value=GUI)
    model = _model(
        budget=budget,
        transport=transport,
        current_grant=lambda: grant,
        clock=lambda: now,
        max_retries=1,
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(model.predict_action, TASK, FRAME)
        assert ready.wait(5)
        with lock:
            locked.set()
            assert contended.wait(5)
            now += 1
            if revoke:
                grant = None
        result = future.result(timeout=5)
    assert result.latency_ms == 1000
    if revoke:
        assert result.error == "not_authorized"
        transport.assert_not_called()
        assert budget.attempts == budget.reserved_microfen == 0
    else:
        assert result.action and transport.call_count == budget.attempts == 1
        assert budget.history[0].latency_ms == 0
        assert budget.reserved_microfen == 1_000_000


def test_host_specific_probe_exception_denies_image_access():
    class Revoked(Exception):
        pass

    resolve, send = Mock(), Mock()
    model = _model(
        current_grant=Mock(side_effect=Revoked("private-canary")),
        resolve_image=resolve,
        transport=send,
    )
    result = model.predict_action(TASK, FRAME)
    assert result.error == "privacy_denied" and model.budget.attempts == 0
    resolve.assert_not_called()
    send.assert_not_called()


def test_rejected_total_only_usage_is_retained_without_inventing_subtotals():
    reply = GUI | {"model": "other", "usage": {"total_tokens": 11001}}
    send = Mock(return_value=reply)
    model = _model(transport=send)
    result = model.predict_action(TASK, FRAME)
    assert result.error == "usage_exceeded" and result.usage == TokenUsage()
    (entry,) = model.budget.history
    assert entry.response_issue == "model_mismatch"
    assert entry.reported_total_tokens == 11001 and entry.usage == TokenUsage()
    assert model.locate_element(FRAME, TASK.instruction) is None
    assert send.call_count == 1


def test_correct_size_zlib_stream_with_invalid_png_filter_is_rejected():
    raw = zlib.decompress(PIXELS)
    png = HEADER + _chunk(b"IDAT", zlib.compress(b"\x05" + raw[1:])) + END
    send = Mock(return_value=GUI)
    model = _with_png(png, send)
    assert model.predict_action(TASK, FRAME).error == "privacy_denied"
    send.assert_not_called()
