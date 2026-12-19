"""Resolve frame-bound actions to integer desktop points without desktop access."""

from fractions import Fraction
from math import floor

from deskagent.schemas import Action, Observation
from deskagent.schemas.action import (
    ClickAction,
    CoordinateSpace,
    DragAction,
    Element,
    Endpoints,
    PointerAction,
)


def _raw_to_desktop(
    x: Fraction | int, y: Fraction | int, frame: Observation
) -> tuple[Fraction, Fraction]:
    # Keep half-open edges exact through scaling, including on negative displays.
    return (
        Fraction(frame.origin_x)
        + x * Fraction(frame.logical_width) / frame.pixel_width,
        Fraction(frame.origin_y)
        + y * Fraction(frame.logical_height) / frame.pixel_height,
    )


def _project(
    x: Fraction, y: Fraction, space: CoordinateSpace, frame: Observation
) -> tuple[Fraction, Fraction]:
    if space == "desktop_logical":
        return x, y
    transform = frame.capture_transform
    if space == "normalized_1000":
        x *= Fraction(transform.model_width if transform else frame.pixel_width, 1000)
        y *= Fraction(transform.model_height if transform else frame.pixel_height, 1000)
    if transform and space in {"normalized_1000", "model_pixels"}:
        width = transform.model_width - transform.pad_left - transform.pad_right
        height = transform.model_height - transform.pad_top - transform.pad_bottom
        crop = transform.crop
        x = crop.x + (x - transform.pad_left) * crop.width / width
        y = crop.y + (y - transform.pad_top) * crop.height / height
    return _raw_to_desktop(x, y, frame)


def _checked_target(x: Fraction, y: Fraction, frame: Observation) -> tuple[int, int]:
    transform = frame.capture_transform
    if transform:
        crop = transform.crop
        left, top = _raw_to_desktop(crop.x, crop.y, frame)
        right, bottom = _raw_to_desktop(
            crop.x + crop.width, crop.y + crop.height, frame
        )
    else:
        left, top = Fraction(frame.origin_x), Fraction(frame.origin_y)
        right, bottom = _raw_to_desktop(frame.pixel_width, frame.pixel_height, frame)
    window = frame.window_bounds
    if window:
        left = max(left, Fraction(window.x))
        top = max(top, Fraction(window.y))
        right = min(right, Fraction(window.x) + Fraction(window.width))
        bottom = min(bottom, Fraction(window.y) + Fraction(window.height))

    target = floor(x), floor(y)
    # A fractional window/crop edge can exclude the actual backend integer.
    for px, py in ((x, y), target):
        if not (left <= px < right and top <= py < bottom):
            raise ValueError("point_out_of_region")
    return target


def validate_desktop_point(x: int, y: int, observation: Observation) -> None:
    """Check a sampled integer cursor against the visible crop and window."""
    if type(x) is not int or type(y) is not int:
        raise ValueError("invalid_cursor")
    _checked_target(Fraction(x), Fraction(y), observation)


class ActionValidator:
    """Validate shared Action and Observation records and resolve pointer targets."""

    def validate(self, action: Action, observation: Observation) -> None:
        """Raise ValueError for stale frames, unresolved targets or excluded points."""
        self.points(action, observation)

    def points(
        self, action: Action, observation: Observation
    ) -> tuple[tuple[int, int], ...]:
        """Check the frame and return ordered, floored desktop points for dispatch."""
        request = action.root
        if request.frame_id != observation.frame_id:
            raise ValueError("frame_mismatch")
        if not isinstance(request, (ClickAction, PointerAction, DragAction)):
            return ()
        parameters = request.parameters
        if isinstance(parameters, Element):
            # The v1 observation has no frame-local element table.
            raise ValueError("unresolved_element")
        space = request.coordinate_space
        if space is None:
            raise ValueError("missing_coordinate_space")
        points = (
            (parameters.start, parameters.end)
            if isinstance(parameters, Endpoints)
            else (parameters,)
        )
        targets = []
        for point in points:
            x, y = _project(Fraction(point.x), Fraction(point.y), space, observation)
            targets.append(_checked_target(x, y, observation))
        return tuple(targets)
