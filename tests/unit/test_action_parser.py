"""Offline Seed body parsing, same-frame previews and dry-run receipts."""

import base64
import json
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

from deskagent.control.executor import ControlledExecutor
from deskagent.models.parser import parse_action
from deskagent.models.preview import preview_action
from deskagent.safety.validator import ActionValidator
from deskagent.schemas import SCHEMA_VERSION, Action, ActionResult, Observation
from deskagent.schemas.action import Point

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SMOKE = FIXTURES / "api_smoke"
CASES = FIXTURES / "provider_actions"
CLICK = json.loads((SMOKE / "gui.json").read_text())["choices"][0]["message"]["content"]
REJECTED = json.loads((CASES / "rejected.json").read_text())["examples"]
REPLAY = json.loads((CASES / "replay.json").read_text())


@pytest.fixture
def frame() -> Observation:
    return Observation(
        frame_id="frame-1",
        image_ref="synthetic-1",
        display_id="fixture",
        pixel_width=64,
        pixel_height=64,
        logical_width=64,
        logical_height=64,
        origin_x=0,
        origin_y=0,
        captured_at=100,
        capture_ms=1,
    )


@pytest.fixture
def transformed() -> Observation:
    # The independent numerical example in docs/research.md.
    return Observation.model_validate(
        dict(
            frame_id="frame-2",
            image_ref="synthetic-2",
            display_id="left",
            pixel_width=1500,
            pixel_height=1125,
            logical_width=1000,
            logical_height=750,
            origin_x=-1200,
            origin_y=80,
            captured_at=100,
            capture_ms=1,
            capture_transform={
                "crop": {"x": 150, "y": 75, "width": 900, "height": 600},
                "model_width": 640,
                "model_height": 480,
                "pad_left": 20,
                "pad_right": 20,
                "pad_top": 40,
                "pad_bottom": 40,
            },
        )
    )


def parse(frame: Observation, body: str = CLICK, **overrides: str) -> Action:
    metadata = dict(action_id="local-1", target="blue square", expected_effect="lit")
    return parse_action(body, observation=frame, **(metadata | overrides))


def point_body(pair: str) -> str:
    return CLICK.replace("500 500", pair)


def test_p0_body_binds_only_local_identifiers_and_intent(frame):
    action = parse(frame)
    assert action.model_dump(exclude_none=True) == {
        "action": "click",
        "action_id": "local-1",
        "frame_id": "frame-1",
        "target": "blue square",
        "expected_effect": "lit",
        "parameters": {"x": 32, "y": 32},
        "coordinate_space": "model_pixels",
    }


def test_seed_blocks_allow_only_xml_whitespace(frame):
    assert parse(
        frame, "\n" + CLICK.replace("><function", ">\r\n  <function")
    ) == parse(frame)
    with pytest.raises(ValueError):
        parse(frame, CLICK.replace("><function", ">\x0b<function"))


@pytest.mark.parametrize(
    ("pair", "expected"), [("0 0", (0, 0)), ("123 741", (8, 47)), ("992 1", (63, 0))]
)
def test_provider_rounds_model_axes_before_projection(frame, pair, expected):
    action = parse(frame, point_body(pair))
    assert action.root.parameters == Point(x=expected[0], y=expected[1])


def test_last_provider_integer_is_valid_on_a_large_image(frame):
    large = frame.model_copy(update={"pixel_width": 1000, "pixel_height": 2000})
    assert parse(large, point_body("999 999")).root.parameters == Point(x=999, y=1998)


def test_exact_half_pixels_use_provider_ties_to_even(frame):
    square = frame.model_copy(update={"pixel_width": 100, "pixel_height": 100})
    assert parse(square, point_body("25 35")).root.parameters == Point(x=2, y=4)


@pytest.mark.parametrize(
    ("pair", "raw", "desktop"),
    [
        ("500 500", (600, 375), (-800, 330)),
        ("250 750", (360, 555), (-960, 450)),
        ("32 84", (150, 75), (-1100, 130)),
        ("123 456", (238.5, 343.5), (-1041, 309)),
    ],
)
def test_crop_scale_padding_and_negative_origin(
    transformed, pair, raw, desktop, executor
):
    action = parse(transformed, point_body(pair))
    step = preview(action, transformed, Image.new("RGB", (1500, 1125)), executor)
    assert step.image.getpixel((int(raw[0]), int(raw[1]))) == (255, 0, 0)
    assert ActionValidator().points(action, transformed) == (desktop,)


@pytest.mark.parametrize("pair", ["30 500", "969 500", "500 82", "500 917"])
def test_reject_all_padding_edges_after_rounding(transformed, pair):
    with pytest.raises(ValueError):
        parse(transformed, point_body(pair))


@pytest.mark.parametrize(
    "pair",
    [
        "999 500",
        "500 999",
        "1000 1",
        "1 1000",
        "0 123.4",
        "500.0 500",
        "-1 0",
        "0 +1",
        "NaN 10",
        "0 Infinity",
        "1 -Inf",
        "1e2 1",
        "５ ０",
        "1",
        "1 2 3 4",
        "",
        "1,2",
        "1 2\n3 4",
    ],
)
def test_reject_invalid_gui_coordinates_and_rounding_overflow(frame, pair):
    with pytest.raises(ValueError):
        parse(frame, point_body(pair))


@pytest.mark.parametrize("body", REJECTED.values(), ids=REJECTED.keys())
def test_reject_unverified_protocols_without_fallback(frame, body):
    with pytest.raises(ValueError):
        parse(frame, body)


@pytest.mark.parametrize(
    "body",
    [
        "",
        None,
        b"click",
        CLICK + CLICK,
        CLICK + " done",
        "note " + CLICK,
        CLICK.replace("click", "unknown"),
        CLICK.replace(' name="point"', ""),
        CLICK.replace('string="true"', 'string="false"'),
        CLICK.replace("<function", '<function frame_id="forged"'),
        CLICK.replace("<point>", '<point action_id="forged">'),
        CLICK.replace(
            "</function>", '<parameter name="extra">x</parameter></function>'
        ),
        CLICK.replace("</parameter>", "</parameter><parameter/>"),
        CLICK.replace("</seed:", '<function name="wait"/></seed:'),
        CLICK.replace("</point>", ""),
        "<!DOCTYPE x>" + CLICK,
        CLICK.replace("500 500", "&#53;00 500"),
        CLICK + " " * 100_000,
    ],
)
def test_only_one_complete_bounded_action_is_accepted(frame, body):
    with pytest.raises(ValueError):
        parse(frame, body)


@pytest.mark.parametrize(
    "metadata",
    [
        {"action_id": "invalid id"},
        {"target": ""},
        {"target": " \t"},
        {"expected_effect": ""},
    ],
)
def test_invalid_metadata_is_rejected_without_leaking_other_fields(frame, metadata):
    with pytest.raises(ValueError) as exc:
        parse(
            frame,
            **(
                {"target": "private-marker", "expected_effect": "private-marker"}
                | metadata
            ),
        )
    assert "private-marker" not in str(exc.value)
    assert exc.value.__cause__ is None


@pytest.fixture
def blue_square() -> Image.Image:
    png = base64.b64decode((SMOKE / "blue_square.png.b64").read_bytes())
    with Image.open(BytesIO(png)) as original:
        return original.convert("RGB")


@pytest.fixture
def executor():
    # Only replace the external effects. Exercise P1's preparation and receipt.
    devices = Mock()
    clock = Mock()
    clock.monotonic.return_value = 1
    controlled = ControlledExecutor(
        mouse=devices.mouse,
        keyboard=devices.keyboard,
        clipboard=devices.clipboard,
        permissions=devices.permissions,
        clock=clock,
    )
    yield Mock(wraps=controlled)
    assert devices.mock_calls == []
    clock.wait.assert_not_called()
    clock.wall_time.assert_not_called()


def preview(action, frame, image, executor, **overrides):
    options = dict(
        current=frame,
        now_s=101,
        images={(frame.frame_id, frame.image_ref): image},
        validator=ActionValidator(),
        executor=executor,
    )
    return preview_action(action, frame, **(options | overrides))


def test_p0_preview_marks_center_on_copy_and_json_roundtrips(
    frame, blue_square, executor
):
    before = blue_square.tobytes()
    action = parse(frame)
    step = preview(action, frame, blue_square, executor)
    assert step.result.status == "DRY_RUN"
    assert (step.result.action_id, step.result.frame_id) == ("local-1", "frame-1")
    executor.execute.assert_called_once_with(action, frame, dry_run=True)
    assert Action.model_validate_json(step.action_json) == action
    assert blue_square.tobytes() == before
    assert blue_square.getpixel((32, 32)) == (0, 0, 255)
    assert step.image.size == (64, 64)
    assert step.image.getpixel((32, 32)) == (255, 0, 0)
    assert step.image.getpixel((0, 0)) == (255, 255, 255)


def test_preview_uses_raw_pixels_before_desktop_quantization(transformed, executor):
    raw = Image.new("RGB", (1500, 1125))
    action = parse(transformed, point_body("123 456"))
    step = preview(action, transformed, raw, executor, now_s=105)
    assert step.image.getpixel((238, 343)) == (255, 0, 0)
    assert step.image.getpixel((239, 344)) != (255, 0, 0)
    assert step.image.getpixel((79, 219)) == (0, 0, 0)
    assert step.result.status == "DRY_RUN"


@pytest.mark.parametrize(
    ("size", "model", "logical", "pair", "pixel", "desktop"),
    [
        (58, 50, 58, "500 500", 29, 29),
        (10, 7, 7, "429 429", 4, 3),
    ],
)
def test_exact_projection_does_not_lose_a_pixel_at_integer_boundaries(
    frame, executor, size, model, logical, pair, pixel, desktop
):
    resized = Observation.model_validate(
        frame.model_dump()
        | dict(
            pixel_width=size,
            pixel_height=size,
            logical_width=logical,
            logical_height=logical,
            capture_transform={
                "crop": {"x": 0, "y": 0, "width": size, "height": size},
                "model_width": model,
                "model_height": model,
            },
        )
    )
    action = parse(resized, point_body(pair))
    step = preview(action, resized, Image.new("RGB", (size, size)), executor)
    assert step.image.getpixel((pixel, pixel)) == (255, 0, 0)
    assert step.image.getpixel((pixel - 1, pixel - 1)) != (255, 0, 0)
    assert ActionValidator().points(action, resized) == ((desktop, desktop),)


@pytest.mark.parametrize(
    ("space", "value"),
    [("normalized_1000", 500), ("desktop_logical", 25), ("screenshot_pixels", 29)],
)
def test_equivalent_replay_coordinates_mark_same_pixel(frame, executor, space, value):
    resized = Observation.model_validate(
        frame.model_dump()
        | dict(
            pixel_width=58,
            pixel_height=58,
            logical_width=50,
            logical_height=50,
            capture_transform={
                "crop": {"x": 0, "y": 0, "width": 58, "height": 58},
                "model_width": 50,
                "model_height": 50,
            },
        )
    )
    action = Action.model_validate(
        parse(resized).model_dump()
        | dict(coordinate_space=space, parameters={"x": value, "y": value})
    )
    step = preview(action, resized, Image.new("RGB", (58, 58)), executor)
    assert step.image.getpixel((29, 29)) == (255, 0, 0)
    assert step.image.getpixel((28, 28)) != (255, 0, 0)
    assert ActionValidator().points(action, resized) == ((25, 25),)


@pytest.mark.parametrize(
    ("kind", "space", "parameters", "raw"),
    [
        ("double_click", "model_pixels", {"x": 160, "y": 360}, (360, 555)),
        ("right_click", "desktop_logical", {"x": -800, "y": 330}, (600, 375)),
        ("move", "normalized_1000", {"x": 250, "y": 750}, (360, 555)),
    ],
)
def test_shared_pointer_spaces_on_original_image(
    transformed, executor, kind, space, parameters, raw
):
    action = Action.model_validate(
        parse(transformed).model_dump()
        | dict(action=kind, coordinate_space=space, parameters=parameters)
    )
    step = preview(action, transformed, Image.new("RGB", (1500, 1125)), executor)
    assert step.image.getpixel(raw) == (255, 0, 0)


def test_internal_drag_marks_both_endpoints(frame, blue_square, executor):
    action = Action.model_validate(
        parse(frame).model_dump()
        | dict(
            action="drag",
            parameters={"start": {"x": 0, "y": 0}, "end": {"x": 63, "y": 63}},
        )
    )
    step = preview(action, frame, blue_square, executor)
    assert step.image.getpixel((0, 0)) == (255, 0, 0)
    assert step.image.getpixel((63, 63)) == (255, 0, 0)


def test_unresolved_element_does_not_produce_a_preview(frame, blue_square, executor):
    action = Action.model_validate(
        parse(frame).model_dump()
        | dict(parameters={"element_id": "unknown"}, coordinate_space=None)
    )
    with pytest.raises(ValueError):
        preview(action, frame, blue_square, executor)
    executor.execute.assert_not_called()


@pytest.mark.parametrize("record", REPLAY["actions"], ids=lambda item: item["action"])
def test_internal_replay_keeps_intent_without_inventing_locations(
    record, frame, blue_square, executor
):
    assert REPLAY["schema_version"] == SCHEMA_VERSION
    action = Action.model_validate_json(json.dumps(record))
    step = preview(action, frame, blue_square, executor)
    assert json.loads(step.action_json) == record
    assert step.image.tobytes() == blue_square.tobytes()
    assert step.image is not blue_square
    if record["action"] in ("finish", "ask_user"):
        assert step.result is None
        executor.execute.assert_not_called()
    else:
        assert step.result.status == "DRY_RUN"
        executor.execute.assert_called_once_with(action, frame, dry_run=True)
    if record["action"] == "type":
        assert "draft" not in repr(step)


@pytest.mark.parametrize(
    "change",
    [
        {"frame_id": "next"},
        {"image_ref": "other-image"},
        {"origin_x": -1},
        {"captured_at": 101},
        {"window_id": "other"},
        {"active_app": "changed"},
    ],
)
def test_superseded_frame_is_rejected_before_dry_run(
    frame, blue_square, executor, change
):
    current = frame.model_copy(update=change)
    with pytest.raises(ValueError):
        preview(parse(frame), frame, blue_square, executor, current=current)
    executor.execute.assert_not_called()


@pytest.mark.parametrize(
    "options",
    [
        {"current": None},
        {"now_s": 99},
        {"now_s": 105.01},
        {"now_s": float("nan")},
        {"now_s": None},
        {"now_s": 10**400},
        {"max_frame_age_s": 10**400},
        {"max_frame_age_s": True},
        {"max_frame_age_s": float("inf")},
        {"max_frame_age_s": 0},
        {"max_frame_age_s": 0.5},
    ],
)
def test_require_fresh_frame_on_replay_clock(frame, blue_square, executor, options):
    with pytest.raises(ValueError):
        preview(parse(frame), frame, blue_square, executor, **options)
    executor.execute.assert_not_called()


def test_revalidate_untrusted_timestamp_before_age_check(frame, blue_square, executor):
    invalid = frame.model_copy(update={"captured_at": "private-marker"})
    with pytest.raises(ValueError) as exc:
        preview(parse(frame), invalid, blue_square, executor)
    assert "private-marker" not in str(exc.value)
    executor.execute.assert_not_called()


@pytest.mark.parametrize(
    "key", [("frame-1", "wrong-ref"), ("wrong-frame", "synthetic-1")]
)
def test_same_size_unrelated_image_is_rejected(frame, blue_square, executor, key):
    with pytest.raises(ValueError):
        preview(parse(frame), frame, blue_square, executor, images={key: blue_square})
    executor.execute.assert_not_called()


def test_resized_model_image_cannot_replace_raw_frame(transformed, executor):
    with pytest.raises(ValueError):
        preview(parse(transformed), transformed, Image.new("RGB", (640, 480)), executor)
    executor.execute.assert_not_called()


def test_action_from_previous_frame_never_reaches_executor(
    frame, blue_square, executor
):
    old = frame.model_copy(update={"frame_id": "old"})
    with pytest.raises(ValueError):
        preview(parse(old), frame, blue_square, executor)
    executor.execute.assert_not_called()


def test_parsed_action_still_needs_local_window_validation(
    frame, blue_square, executor
):
    limited = Observation.model_validate(
        frame.model_dump()
        | {"window_bounds": {"x": 0, "y": 0, "width": 32, "height": 64}}
    )
    action = parse(limited)
    with pytest.raises(ValueError):
        preview(action, limited, blue_square, executor)
    executor.execute.assert_not_called()


def test_unsupported_hotkey_blocked_by_p1_produces_no_preview(
    frame, blue_square, executor
):
    action = Action.model_validate_json(
        json.dumps(REPLAY["actions"][1] | {"parameters": {"keys": ["invalid-key"]}})
    )
    with pytest.raises(ValueError):
        preview(action, frame, blue_square, executor)
    executor.execute.assert_called_once_with(action, frame, dry_run=True)


@pytest.mark.parametrize(
    "update", [{"action_id": "other"}, {"frame_id": "other"}, {"status": "EXECUTED"}]
)
def test_require_matching_dry_run_receipt(frame, blue_square, executor, update):
    executor.execute.return_value = ActionResult.model_validate(
        dict(action_id="local-1", frame_id="frame-1", status="DRY_RUN", execute_ms=0)
        | update
    )
    with pytest.raises(ValueError):
        preview(parse(frame), frame, blue_square, executor)
