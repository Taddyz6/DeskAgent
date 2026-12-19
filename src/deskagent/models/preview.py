"""Validate one synthetic replay step and annotate its raw screenshot in memory."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from math import floor, isfinite

from PIL import Image, ImageDraw

from deskagent.ports import ActionValidator, Executor
from deskagent.schemas import Action, ActionResult, Observation
from deskagent.schemas.action import (
    ClickAction,
    CoordinateSpace,
    DragAction,
    Endpoints,
    PointerAction,
    Point,
)


@dataclass(frozen=True, slots=True)
class StepPreview:
    """One local preview. Keep full action JSON and image out of shared logs.

    A missing receipt identifies an orchestration request, never task success.
    """

    action_json: str = field(repr=False)
    image: Image.Image = field(repr=False)
    result: ActionResult | None


def _pixel(point: Point, space: CoordinateSpace, frame: Observation) -> tuple[int, int]:
    # Rasterize only after P1 validation. Neither a floored desktop point nor a
    # continuous float projection preserves all pixel edges (25 * (58 / 50) < 29).
    x, y = Fraction(point.x), Fraction(point.y)
    transform = frame.capture_transform
    if space == "desktop_logical":
        x = (
            (x - Fraction(frame.origin_x))
            * frame.pixel_width
            / Fraction(frame.logical_width)
        )
        y = (
            (y - Fraction(frame.origin_y))
            * frame.pixel_height
            / Fraction(frame.logical_height)
        )
    elif space != "screenshot_pixels":
        # Shared normalized values are continuous. Only the Seed parser rounds.
        width = transform.model_width if transform else frame.pixel_width
        height = transform.model_height if transform else frame.pixel_height
        if space == "normalized_1000":
            x *= Fraction(width, 1000)
            y *= Fraction(height, 1000)
        if transform:
            crop = transform.crop
            width -= transform.pad_left + transform.pad_right
            height -= transform.pad_top + transform.pad_bottom
            x = crop.x + (x - transform.pad_left) * crop.width / width
            y = crop.y + (y - transform.pad_top) * crop.height / height
    return floor(x), floor(y)


def _markers(action: Action, frame: Observation) -> list[tuple[int, int]]:
    request = action.root
    if not isinstance(request, (ClickAction, PointerAction, DragAction)):
        return []
    space = request.coordinate_space
    parameters = request.parameters
    if space is None or not isinstance(parameters, (Point, Endpoints)):
        raise ValueError("unresolved_point")
    points = (
        (parameters.start, parameters.end)
        if isinstance(parameters, Endpoints)
        else (parameters,)
    )
    return [_pixel(point, space, frame) for point in points]


def _annotate(original: Image.Image, markers: list[tuple[int, int]]) -> Image.Image:
    image = original.convert("RGB")
    draw = ImageDraw.Draw(image)
    if len(markers) == 2:
        draw.line(markers, fill="red", width=1)
    for x, y in markers:
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline="white", width=2)
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline="red")
        draw.line((x - 2, y, x + 2, y), fill="red")
        draw.line((x, y - 2, x, y + 2), fill="red")
    return image


def preview_action(
    action: Action,
    observation: Observation,
    *,
    current: Observation | None,
    now_s: float,
    images: Mapping[tuple[str, str], Image.Image],
    validator: ActionValidator,
    executor: Executor,
    max_frame_age_s: float = 5,
) -> StepPreview:
    """Preview a candidate on a copy of the matching synthetic original.

    Supply the source observation, the replay's current observation and its
    clock in Unix seconds. Bind each (frame_id, image_ref) to immutable raw
    pixels for the lifetime of the replay. No paths or model images are read.
    Raises ValueError on stale data, failed validation or a bad dry-run receipt.
    The caller handles finish and ask_user without a desktop execution result.
    """
    try:
        # Control requests bypass the executor, so also recheck them here.
        action = Action.model_validate(action.model_dump(warnings=False))
        frame = Observation.model_validate(observation.model_dump(warnings=False))
    except ValueError:
        raise ValueError("invalid_replay_record") from None
    try:
        valid_clock = all(
            type(value) in (float, int) and isfinite(value)
            for value in (now_s, max_frame_age_s)
        )
    except OverflowError:
        valid_clock = False
    if (
        current != frame
        or not valid_clock
        or max_frame_age_s <= 0
        or not 0 <= now_s - frame.captured_at <= max_frame_age_s
    ):
        raise ValueError("stale_frame")
    try:
        validator.validate(action, frame)
        markers = _markers(action, frame)
    except (ValueError, OverflowError):
        raise ValueError("invalid_preview_action") from None
    original = images.get((frame.frame_id, frame.image_ref))
    if original is None or original.size != (frame.pixel_width, frame.pixel_height):
        raise ValueError("missing_or_mismatched_image")

    result = None
    request = action.root
    if request.action not in ("finish", "ask_user"):
        result = executor.execute(action, frame, dry_run=True)
        if (
            result.status != "DRY_RUN"
            or result.action_id != request.action_id
            or result.frame_id != request.frame_id
        ):
            raise ValueError("invalid_dry_run")
    return StepPreview(
        action_json=action.model_dump_json(exclude_none=True),
        image=_annotate(original, markers),
        result=result,
    )
