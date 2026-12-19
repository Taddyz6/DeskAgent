"""Reversible point mappings between a captured image and its logical desktop."""

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from math import inf, isfinite, nextafter
from operator import attrgetter
from typing import Literal

from deskagent.schemas import Observation
from deskagent.schemas.action import Point
from deskagent.schemas.observation import CaptureTransform, PixelCrop


class StaleFrameError(ValueError):
    """The captured frame or its geometry no longer matches the current frame."""


def _coordinate_float(
    value: Fraction, start: float | Fraction, end: float | Fraction
) -> float:
    """Represent an in-segment point without collapsing it onto an integer edge."""
    rounded = float(value)
    if rounded.is_integer() and value != rounded:
        rounded = nextafter(rounded, -inf if value < rounded else inf)
    # A desktop or normalized cut can itself be the adjacent float. The
    # half-open segment takes priority when there is no closer interior float.
    if rounded >= end:
        rounded = nextafter(rounded, -inf)
    elif rounded < start:
        rounded = nextafter(rounded, inf)
    if not start <= rounded < end:
        raise ValueError("no representable point inside the visible region")
    return rounded


@dataclass(frozen=True, kw_only=True)
class Normalization:
    """Adapter-supplied interval and divisor for both model-image axes.

    upper_inclusive controls acceptance of the upper bound. The default scale
    is the full model width/height. Set align_corners to use the last pixel
    index instead. On a one-pixel corner-aligned axis only the lower endpoint
    is reversible. A restricted interval may cover less than the full divisor.
    The model adapter owns any protocol-specific integer rounding.
    """

    lower: float
    upper: float
    denominator: float
    upper_inclusive: bool = False
    align_corners: bool = False

    def __post_init__(self) -> None:
        if not all(isfinite(v) for v in (self.lower, self.upper, self.denominator)):
            raise ValueError("normalization parameters must be finite")
        if not 0 < self.upper - self.lower <= self.denominator:
            raise ValueError("normalization interval must fit a positive divisor")

    def _check(self, value: float | Fraction) -> None:
        if not self.lower <= value <= self.upper or (
            value == self.upper and not self.upper_inclusive
        ):
            raise ValueError("point outside adapter interval")

    def _to_pixel(self, value: float, size: int) -> Fraction:
        self._check(value)
        span = size - 1 if self.align_corners else size
        if span == 0 and value != self.lower:
            raise ValueError("one-pixel aligned axis requires the lower endpoint")
        return (
            (Fraction(value) - Fraction(self.lower)) * span / Fraction(self.denominator)
        )

    def _from_pixel(
        self, value: Fraction, size: int, start: float, end: float
    ) -> float:
        span = size - 1 if self.align_corners else size
        if span == 0:
            if value != 0:
                raise ValueError("point outside the single aligned pixel")
            return self.lower
        lower = Fraction(self.lower)
        scale = Fraction(self.denominator) / span
        result = lower + value * scale
        self._check(result)
        # Apply the content cuts in the output space as well, so the returned
        # float never lands in padding when converted back to the model image.
        stop = lower + Fraction(end) * scale
        if not self.upper_inclusive:
            stop = min(stop, Fraction(self.upper))
        return _coordinate_float(result, lower + Fraction(start) * scale, stop)


_Space = Literal["model_pixels", "screenshot_pixels", "desktop_logical"] | Normalization
# Axis cuts in order: frame start, visible crop start, crop end, frame end.
_AxisCuts = tuple[float, float, float, float]
_frame_geometry = attrgetter(
    "frame_id",
    "image_ref",
    "display_id",
    "origin_x",
    "origin_y",
    "logical_width",
    "logical_height",
    "pixel_width",
    "pixel_height",
    "capture_transform",
    "window_id",
    "window_bounds",
)


@dataclass(frozen=True)
class _Axis:
    cuts: _AxisCuts
    raw_start: int
    pixels_per_unit: Fraction


def _desktop_axis(
    origin: float, size: float, pixels: int, crop_start: int, crop_size: int
) -> _Axis:
    # Round each shared boundary once, including the negative desktop origin.
    # A reverse transform can then classify the same representable endpoint.
    start = Fraction(origin)
    scale = Fraction(size) / pixels
    cuts = (
        origin,
        float(start + crop_start * scale),
        float(start + (crop_start + crop_size) * scale),
        origin + size,
    )
    return _Axis(cuts, 0, 1 / scale)


def _project_axis(
    value: Fraction,
    source: _Axis,
    target: _Axis,
    grid: Normalization | None,
    model_size: int,
) -> float:
    """Project within the corresponding half-open segment on the target axis."""
    if not source.cuts[0] <= value < source.cuts[-1]:
        raise ValueError("point outside the visible region")
    segment = bisect_right(source.cuts, value) - 1
    start, end = target.cuts[segment : segment + 2]
    if start == end:
        raise ValueError("point outside the visible region")
    if source is target:
        result = value
    elif value == source.cuts[segment]:
        result = Fraction(start)
    else:
        # Rounding a scale first can move even a model-image centre to the
        # pixel just left of its true position. Compose both maps exactly.
        offset = value - Fraction(source.cuts[0])
        raw = source.raw_start + offset * source.pixels_per_unit
        result = (
            Fraction(target.cuts[0]) + (raw - target.raw_start) / target.pixels_per_unit
        )
    if grid is not None:
        return grid._from_pixel(result, model_size, start, end)
    return _coordinate_float(result, start, end)


class FrameCoordinates:
    """Bind the crop, model image and logical desktop geometry to one observation."""

    def __init__(self, observation: Observation) -> None:
        self._observation = observation
        raw = PixelCrop(
            x=0, y=0, width=observation.pixel_width, height=observation.pixel_height
        )
        transform = observation.capture_transform or CaptureTransform(
            crop=raw, model_width=raw.width, model_height=raw.height
        )
        self._transform = transform
        crop = transform.crop
        left, right = transform.pad_left, transform.model_width - transform.pad_right
        top, bottom = transform.pad_top, transform.model_height - transform.pad_bottom
        self._regions: dict[str, tuple[_Axis, _Axis]] = {
            "screenshot_pixels": (
                _Axis((0, crop.x, crop.x + crop.width, raw.width), 0, Fraction(1)),
                _Axis((0, crop.y, crop.y + crop.height, raw.height), 0, Fraction(1)),
            ),
            # The unpadded content corresponds only to the middle (crop) segment.
            "model_pixels": (
                _Axis(
                    (left, left, right, right),
                    crop.x,
                    Fraction(crop.width, right - left),
                ),
                _Axis(
                    (top, top, bottom, bottom),
                    crop.y,
                    Fraction(crop.height, bottom - top),
                ),
            ),
            "desktop_logical": (
                _desktop_axis(
                    observation.origin_x,
                    observation.logical_width,
                    raw.width,
                    crop.x,
                    crop.width,
                ),
                _desktop_axis(
                    observation.origin_y,
                    observation.logical_height,
                    raw.height,
                    crop.y,
                    crop.height,
                ),
            ),
        }

    def check_current(self, current: Observation | None) -> None:
        """Raise StaleFrameError if the current capture cannot confirm the mapping."""
        if current is self._observation:
            return
        if current is None or _frame_geometry(current) != _frame_geometry(
            self._observation
        ):
            raise StaleFrameError("frame or geometry changed")

    def convert(
        self,
        point: Point,
        source: _Space,
        target: _Space,
        *,
        current: Observation | None,
    ) -> Point:
        """Convert continuous points using the capture service's current observation.

        Pass a Normalization as either space for adapter coordinates. The full
        raw frame corresponds to the logical region; only the crop corresponds
        to unpadded model content. Out-of-bounds points raise ValueError.
        """
        self.check_current(current)
        width = self._transform.model_width
        height = self._transform.model_height
        if isinstance(source, Normalization):
            x = source._to_pixel(point.x, width)
            y = source._to_pixel(point.y, height)
            source = "model_pixels"
        else:
            x, y = Fraction(point.x), Fraction(point.y)
        grid = None
        if isinstance(target, Normalization):
            grid = target
            target = "model_pixels"
        try:
            source_x, source_y = self._regions[source]
            target_x, target_y = self._regions[target]
        except KeyError as error:
            raise ValueError("unknown coordinate space") from error

        return Point(
            x=_project_axis(x, source_x, target_x, grid, width),
            y=_project_axis(y, source_y, target_y, grid, height),
        )
