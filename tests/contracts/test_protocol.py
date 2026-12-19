"""Offline checks using synthetic wire records."""

import json

import pytest
from pydantic import ValidationError

from deskagent.schemas import (
    Action,
    ActionResult,
    Feedback,
    ModelResponse,
    Observation,
    TaskState,
)


def action(name="click", parameters=None, **changes):
    record = {
        "action_id": "a1",
        "frame_id": "f1",
        "action": name,
        "target": "测试窗口",
        "expected_effect": "显示预期状态",
        "parameters": {"x": 0, "y": 999} if parameters is None else parameters,
    }
    if name in {"click", "double_click", "right_click", "move", "drag"}:
        record["coordinate_space"] = "normalized_1000"
    record.update(changes)
    return record


@pytest.mark.parametrize(
    ("name", "parameters"),
    [
        ("click", {"x": 0, "y": 999.5}),
        ("double_click", {"x": 5, "y": 10}),
        ("right_click", {"x": 5, "y": 10}),
        ("move", {"x": 5, "y": 10}),
        ("drag", {"start": {"x": 1, "y": 2}, "end": {"x": 3, "y": 4}}),
        ("type", {"text": " 中文 "}),
        ("hotkey", {"keys": ["command", "a"]}),
        ("scroll", {"direction": "down", "amount": 3}),
        ("wait", {"seconds": 0.25}),
        ("finish", {"result": "目标已出现"}),
        ("ask_user", {"reason": "需要确认"}),
    ],
)
def test_action_wire_roundtrip(name, parameters):
    wire = action(name, parameters)
    parsed = Action.model_validate_json(json.dumps(wire))
    assert json.loads(parsed.model_dump_json(exclude_none=True)) == wire


@pytest.mark.parametrize(
    "wire",
    [
        action("shell", {"command": "anything"}),
        action(parameters={"x": 1000, "y": 0}),
        action(parameters={"x": float("nan"), "y": 0}),
        action(parameters={"x": "1", "y": 0}),
        action("drag", {"start": {"x": 1, "y": 2}, "end": {"x": -1, "y": 2}}),
        action(parameters={"element_id": "row_1"}),  # coordinate space on an element ID
        action(parameters={"x": 1, "y": 2, "element_id": "row_1"}),
        action(frame_id=""),
        action(target="  "),
        action("type", {"text": "a" * 4097}),
        action("wait", {"seconds": 31}),
        action("wait", {"seconds": True}),
        action("wait", {"seconds": 1, "opaque": 2}),
        action("type", {"text": "ok"}, extra=1),
        action("hotkey", {"keys": []}),
        action("scroll", {"direction": "forward", "amount": 1}),
    ],
)
def test_invalid_wire_rejected(wire):
    with pytest.raises(ValidationError):
        Action.model_validate_json(json.dumps(wire))


FRAME = {
    "frame_id": "f1",
    "image_ref": "mem-f1",
    "display_id": "display-test",
    "pixel_width": 100,
    "pixel_height": 80,
    "origin_x": -50,
    "origin_y": 10,
    "logical_width": 50,
    "logical_height": 40,
    "captured_at": 1_800_000_000,
    "capture_ms": 4.25,
}


def test_crop_resize_padding_metadata():
    transform = {
        "crop": {"x": 20, "y": 10, "width": 40, "height": 30},
        "model_width": 100,
        "model_height": 70,
        "pad_left": 10,
        "pad_right": 10,
        "pad_top": 5,
        "pad_bottom": 5,
    }
    observation = Observation.model_validate(dict(FRAME, capture_transform=transform))
    assert observation.capture_transform.crop.width == 40
    for changes in (
        {"pad_bottom": 65},
        {"crop": {"x": 70, "y": 0, "width": 40, "height": 1}},
    ):
        with pytest.raises(ValidationError):
            Observation.model_validate(
                dict(FRAME, capture_transform=transform | changes)
            )


def test_frame_scoped_element_id_and_negative_desktop_origin():
    by_element = action(parameters={"element_id": "row_1"})
    del by_element["coordinate_space"]
    assert Action.model_validate(by_element).root.parameters.element_id == "row_1"
    assert Action.model_validate(
        action(parameters={"x": -5, "y": 19}, coordinate_space="desktop_logical")
    )
    with pytest.raises(ValidationError):
        Action.model_validate(
            action(parameters={"x": -5, "y": 19}, coordinate_space="screenshot_pixels")
        )


def test_model_response_requires_one_outcome_for_its_frame():
    meta = dict(
        task_id="t1", request_id="r1", frame_id="f1", model_id="fixture", latency_ms=5
    )
    assert ModelResponse(**meta, action=action()).usage is None
    for payload in (
        {},
        {"error": "parse", "action": action()},
        {"action": action(frame_id="f2")},
    ):
        with pytest.raises(ValidationError):
            ModelResponse(**meta, **payload)


def test_success_requires_correlated_goal_verification():
    state = dict(
        task_id="t1",
        instruction="打开测试窗口",
        success_condition="测试窗口可见",
        current_step=1,
        status="SUCCESS",
    )
    result = dict(action_id="a1", frame_id="f1", status="EXECUTED", execute_ms=12)
    feedback = dict(
        action_id="a1",
        frame_id="f1",
        after_frame_id="f2",
        scope="task",
        verdict="PASS",
        evidence="测试窗口可见",
        verify_ms=2,
    )
    step = dict(action=action(), result=result, feedback=feedback)
    assert TaskState(**state, action_history=(step,)).status == "SUCCESS"
    for bad_step in (
        dict(step, feedback=None),
        dict(step, feedback=dict(feedback, verdict="UNKNOWN")),
        dict(step, feedback=dict(feedback, scope="action")),
        dict(step, result=dict(result, status="DRY_RUN")),
        dict(step, result=dict(result, action_id="other")),
        dict(step, feedback=dict(feedback, frame_id="other")),
    ):
        with pytest.raises(ValidationError):
            TaskState(**state, action_history=(bad_step,))


def test_execution_and_verification_are_separate():
    with pytest.raises(ValidationError):
        ActionResult(action_id="a1", frame_id="f1", execute_ms=2, status="SUCCESS")
    with pytest.raises(ValidationError):
        Feedback(
            action_id="a1",
            frame_id="f1",
            after_frame_id="f1",
            scope="task",
            verdict="PASS",
            verify_ms=2,
            evidence="same frame",
        )


def test_finish_request_needs_fresh_goal_evidence():
    step = {"action": action("finish", {"result": "done"})}
    state = dict(
        task_id="t",
        instruction="计算 2+2",
        success_condition="显示 4",
        current_step=1,
        status="SUCCESS",
    )
    with pytest.raises(ValidationError):
        TaskState(**state, action_history=(step,))
    feedback = dict(
        action_id="a1",
        frame_id="f1",
        after_frame_id="f2",
        scope="task",
        verdict="PASS",
        evidence="读数为 4",
        verify_ms=3,
    )
    assert (
        TaskState(**state, action_history=(dict(step, feedback=feedback),)).status
        == "SUCCESS"
    )


def test_uncertain_execution_retains_error_and_fresh_evidence():
    result = dict(action_id="a1", frame_id="f1", status="UNCERTAIN", execute_ms=30)
    with pytest.raises(ValidationError):
        ActionResult(**result)
    assert ActionResult(**result, error="UncertainSideEffect").status == "UNCERTAIN"
    assert (
        Feedback(
            action_id="a1",
            frame_id="f1",
            scope="task",
            verdict="UNKNOWN",
            evidence="无法取得后续画面",
            verify_ms=2,
        ).after_frame_id
        is None
    )
