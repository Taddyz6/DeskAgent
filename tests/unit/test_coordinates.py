"""Offline frame-bound coordinate checks with synthetic, measured geometry."""

from math import inf, nextafter
from typing import Literal

import pytest

from deskagent.perception.coordinates import (
    FrameCoordinates,
    Normalization,
    StaleFrameError,
)
from deskagent.schemas import Observation
from deskagent.schemas.action import Point
from deskagent.schemas.observation import CaptureTransform, PixelCrop


@pytest.fixture
def frame() -> Observation:
    return Observation(
        frame_id="region-1",
        display_id="left",
        image_ref="memory-region-1",
        pixel_width=300,
        pixel_height=180,
        origin_x=-260,
        origin_y=13,
        logical_width=200,
        logical_height=144,
        captured_at=1,
        capture_ms=4,
        capture_transform=CaptureTransform(
            crop=PixelCrop(x=30, y=20, width=180, height=100),
            model_width=160,
            model_height=90,
            pad_left=9,
            pad_right=16,
            pad_top=4,
            pad_bottom=11,
        ),
    )


def test_model_crop_resize_padding_and_desktop_chain(frame):
    coords = FrameCoordinates(frame)
    model = Point(x=42.75, y=22.75)
    raw = Point(x=75, y=45)
    desktop = Point(x=-210, y=49)

    assert (
        coords.convert(model, "model_pixels", "screenshot_pixels", current=frame) == raw
    )
    assert (
        coords.convert(raw, "screenshot_pixels", "desktop_logical", current=frame)
        == desktop
    )
    assert (
        coords.convert(desktop, "desktop_logical", "model_pixels", current=frame)
        == model
    )


def test_identity_transform_preserves_exact_pixel_indices(frame):
    frame = frame.model_copy(update={"capture_transform": None})
    current = Observation.model_validate_json(frame.model_dump_json())
    point = Point(x=55, y=79)
    coords = FrameCoordinates(frame)
    assert (
        coords.convert(point, "model_pixels", "screenshot_pixels", current=current)
        == point
    )
    assert (
        coords.convert(point, "screenshot_pixels", "model_pixels", current=current)
        == point
    )


@pytest.mark.parametrize(
    ("source", "x", "y", "target"),
    [
        ("model_pixels", 8.99, 4, "desktop_logical"),
        ("model_pixels", 144, 4, "desktop_logical"),
        ("model_pixels", 9, 3.99, "desktop_logical"),
        ("model_pixels", 9, 79, "screenshot_pixels"),
        ("screenshot_pixels", 29.99, 20, "model_pixels"),
        ("screenshot_pixels", 210, 20, "model_pixels"),
        ("screenshot_pixels", 30, 120, "model_pixels"),
        ("screenshot_pixels", 300, 0, "desktop_logical"),
        ("screenshot_pixels", 0, -1, "desktop_logical"),
        ("desktop_logical", -261, 13, "screenshot_pixels"),
        ("desktop_logical", -60, 13, "screenshot_pixels"),
        ("desktop_logical", -260, 157, "screenshot_pixels"),
    ],
)
def test_half_open_frame_crop_and_padding(frame, source, x, y, target):
    with pytest.raises(ValueError):
        FrameCoordinates(frame).convert(Point(x=x, y=y), source, target, current=frame)


@pytest.mark.parametrize(
    ("model", "raw"),
    [
        (Point(x=9, y=4), Point(x=30, y=20)),
        (Point(x=143.625, y=78.625), Point(x=209.5, y=119.5)),
    ],
)
def test_first_and_last_content_pixels_roundtrip(frame, model, raw):
    coords = FrameCoordinates(frame)
    assert (
        coords.convert(model, "model_pixels", "screenshot_pixels", current=frame) == raw
    )
    assert (
        coords.convert(raw, "screenshot_pixels", "model_pixels", current=frame) == model
    )


@pytest.mark.parametrize(
    "changed",
    [
        {"frame_id": "region-2"},
        {"display_id": "right"},
        {"pixel_width": 301},
        {"pixel_height": 181},
        {"logical_width": 201},
        {"logical_height": 145},
        {"origin_x": -259},
        {"origin_y": 12},
        {"capture_transform": None},
    ],
)
def test_new_frame_or_changed_geometry_rejected(frame, changed):
    current = Observation.model_validate(frame.model_dump() | changed)
    with pytest.raises(StaleFrameError):
        FrameCoordinates(frame).convert(
            Point(x=10, y=10), "model_pixels", "desktop_logical", current=current
        )


def test_adapter_denominator_and_shifted_range_without_preprocessing(frame):
    frame = frame.model_copy(update={"capture_transform": None})
    coords = FrameCoordinates(frame)
    # The adapter accepts a restricted interval on a 400-unit grid.
    grid = Normalization(lower=10, upper=310, denominator=400)
    point = Point(x=110, y=210)
    desktop = Point(x=-210, y=85)
    assert coords.convert(point, grid, "desktop_logical", current=frame) == desktop
    assert coords.convert(desktop, "desktop_logical", grid, current=frame) == point
    for x in (9.99, 310):
        with pytest.raises(ValueError):
            coords.convert(Point(x=x, y=10), grid, "screenshot_pixels", current=frame)


def test_inclusive_adapter_maps_its_endpoints_to_pixel_indices(frame):
    frame = frame.model_copy(update={"capture_transform": None})
    grid = Normalization(
        lower=-1, upper=1, denominator=2, upper_inclusive=True, align_corners=True
    )
    coords = FrameCoordinates(frame)
    normalized = Point(x=1, y=-1)
    model = Point(x=299, y=0)
    assert coords.convert(normalized, grid, "model_pixels", current=frame) == model
    assert coords.convert(model, "model_pixels", grid, current=frame) == normalized
    with pytest.raises(ValueError):
        coords.convert(Point(x=1.01, y=0), grid, "model_pixels", current=frame)
    with pytest.raises(ValueError):
        coords.convert(Point(x=299.5, y=0), "model_pixels", grid, current=frame)


def test_inclusive_grid_divided_by_full_extent_before_adapter_rounding(frame):
    frame = frame.model_copy(update={"capture_transform": None})
    coords = FrameCoordinates(frame)
    grid = Normalization(lower=0, upper=999, denominator=1000, upper_inclusive=True)
    middle = coords.convert(Point(x=500, y=500), grid, "model_pixels", current=frame)
    assert middle == Point(x=150, y=90)
    edge = coords.convert(Point(x=999, y=0), grid, "model_pixels", current=frame)
    assert (edge.x, edge.y) == pytest.approx((299.7, 0))


@pytest.mark.parametrize(
    ("lower", "upper", "denominator"),
    [(1, 1, 1), (1, 0, 1), (0, 1, 0), (0, 2, 1), (0, float("inf"), 1)],
)
def test_invalid_normalization_interval_rejected(lower, upper, denominator):
    with pytest.raises(ValueError):
        Normalization(lower=lower, upper=upper, denominator=denominator)


def test_normalized_roundtrip_through_crop_to_negative_desktop(frame):
    grid = Normalization(lower=0, upper=1024, denominator=1024)
    coords = FrameCoordinates(frame)
    point = Point(x=256, y=512)
    desktop = coords.convert(point, grid, "desktop_logical", current=frame)
    assert (desktop.x, desktop.y) == pytest.approx(
        (-212.4444444444, 72.7333333333), abs=1e-9, rel=0
    )
    recovered = coords.convert(desktop, "desktop_logical", grid, current=frame)
    assert (recovered.x, recovered.y) == pytest.approx((256, 512), abs=1e-9, rel=0)
    with pytest.raises(ValueError):
        coords.convert(Point(x=0, y=512), grid, "desktop_logical", current=frame)


def _fractional_crop_frame(*, origin_y: int = 0, crop_y: int = 0) -> Observation:
    return Observation(
        frame_id="fractional-edges",
        image_ref="synthetic-crop",
        display_id="left",
        pixel_width=2160,
        pixel_height=1350,
        origin_x=-1440,
        origin_y=origin_y,
        logical_width=1440,
        logical_height=900,
        captured_at=1,
        capture_ms=1,
        capture_transform=CaptureTransform(
            crop=PixelCrop(x=2, y=crop_y, width=300, height=300),
            model_width=150,
            model_height=150,
        ),
    )


@pytest.mark.parametrize("x", [2, 302])
def test_raw_crop_edges_keep_their_meaning_through_desktop(x):
    frame = _fractional_crop_frame()
    coords = FrameCoordinates(frame)
    raw = Point(x=x, y=3)
    desktop = coords.convert(raw, "screenshot_pixels", "desktop_logical", current=frame)
    assert desktop == Point(x=-1440 + x * (2 / 3), y=2)
    sources: dict[Literal["screenshot_pixels", "desktop_logical"], Point] = {
        "screenshot_pixels": raw,
        "desktop_logical": desktop,
    }
    for source, point in sources.items():
        if x == 2:
            assert coords.convert(
                point, source, "model_pixels", current=frame
            ) == Point(x=0, y=1.5)
        else:
            with pytest.raises(ValueError):
                coords.convert(point, source, "model_pixels", current=frame)


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize(
    ("source", "middle"),
    [
        ("desktop_logical", "screenshot_pixels"),
        ("screenshot_pixels", "desktop_logical"),
        ("model_pixels", "desktop_logical"),
        ("model_pixels", "screenshot_pixels"),
    ],
)
def test_crop_edge_neighbours_in_source_space(axis, source, middle):
    frame = _fractional_crop_frame(origin_y=-900, crop_y=2)
    coords = FrameCoordinates(frame)
    # Exact mathematical desktop cuts on x are -4316/3 and -3716/3;
    # their nearest representable floats are the cuts callers observe.
    edges: dict[str, dict[str, tuple[float, float]]] = {
        "screenshot_pixels": {"x": (2, 302), "y": (2, 302)},
        "desktop_logical": {"x": (-4316 / 3, -3716 / 3), "y": (-2696 / 3, -2096 / 3)},
        "model_pixels": {"x": (0, 150), "y": (0, 150)},
    }
    low, high = edges[source][axis]
    inside = {
        "desktop_logical": Point(x=-1400, y=-800),
        "screenshot_pixels": Point(x=30, y=30),
        "model_pixels": Point(x=20, y=20),
    }[source]
    for value in (low, nextafter(low, inf), nextafter(high, -inf)):
        p = inside.model_copy(update={axis: value})
        direct = coords.convert(p, source, "model_pixels", current=frame)
        projected = coords.convert(p, source, middle, current=frame)
        returned = coords.convert(projected, middle, "model_pixels", current=frame)
        for model in (direct, returned):
            mapped = model.x if axis == "x" else model.y
            assert 0 <= mapped < 150
            if value == low:
                assert mapped == 0
    for value in (nextafter(low, -inf), high, nextafter(high, inf)):
        p = inside.model_copy(update={axis: value})
        with pytest.raises(ValueError):
            coords.convert(p, source, "model_pixels", current=frame)
        if source == "model_pixels":
            with pytest.raises(ValueError):
                coords.convert(p, source, middle, current=frame)
        else:
            projected = coords.convert(p, source, middle, current=frame)
            with pytest.raises(ValueError):
                coords.convert(projected, middle, "model_pixels", current=frame)


def _scaled_frame(
    transform: CaptureTransform, *, width: int = 64, height: int = 64
) -> Observation:
    return Observation(
        frame_id="scaled",
        image_ref="synthetic-scaled",
        display_id="left",
        pixel_width=width,
        pixel_height=height,
        logical_width=width / 2,
        logical_height=height / 2,
        origin_x=-40,
        origin_y=6,
        captured_at=100,
        capture_ms=1,
        capture_transform=transform,
    )


@pytest.mark.parametrize(
    ("width", "height", "crop_width", "model_width", "pad_y", "model", "raw"),
    [
        (58, 40, 58, 50, 10, Point(x=25, y=30), Point(x=29, y=20)),
        (64, 64, 48, 94, 1, Point(x=47, y=33), Point(x=24, y=32)),
    ],
)
def test_step_centers_project_to_exact_pixel_indices(
    width, height, crop_width, model_width, pad_y, model, raw
):
    frame = _scaled_frame(
        CaptureTransform(
            crop=PixelCrop(x=0, y=0, width=crop_width, height=height),
            model_width=model_width,
            model_height=height + 2 * pad_y,
            pad_top=pad_y,
            pad_bottom=pad_y,
        ),
        width=width,
        height=height,
    )
    coords = FrameCoordinates(frame)
    assert (
        coords.convert(model, "model_pixels", "screenshot_pixels", current=frame) == raw
    )
    assert (
        coords.convert(raw, "screenshot_pixels", "model_pixels", current=frame) == model
    )


@pytest.mark.parametrize(
    ("axis", "model_edge", "raw_edge", "hits"),
    [
        ("x", 5, 24, [False, True, True]),
        ("x", 37, 40, [True, False, False]),
        ("y", 4, 24, [False, True, True]),
        ("y", 36, 40, [True, False, False]),
    ],
)
def test_blue_square_edges_and_immediate_neighbours(axis, model_edge, raw_edge, hits):
    frame = _scaled_frame(
        CaptureTransform(
            crop=PixelCrop(x=23, y=23, width=30, height=30),
            model_width=68,
            model_height=66,
            pad_left=3,
            pad_right=5,
            pad_top=2,
            pad_bottom=4,
        )
    )
    coords = FrameCoordinates(frame)
    points = []
    for value in (nextafter(model_edge, -inf), model_edge, nextafter(model_edge, inf)):
        model = Point(x=value, y=20) if axis == "x" else Point(x=20, y=value)
        points.append(
            coords.convert(model, "model_pixels", "screenshot_pixels", current=frame)
        )
    assert [getattr(p, axis) for p in points] == [
        nextafter(raw_edge, -inf),
        raw_edge,
        nextafter(raw_edge, inf),
    ]
    assert [24 <= p.x < 40 and 24 <= p.y < 40 for p in points] == hits
    for point, expected in zip(points, hits, strict=True):
        desktop = coords.convert(
            point, "screenshot_pixels", "desktop_logical", current=frame
        )
        recovered = coords.convert(
            desktop, "desktop_logical", "screenshot_pixels", current=frame
        )
        assert (24 <= recovered.x < 40 and 24 <= recovered.y < 40) is expected


@pytest.mark.parametrize(
    ("model", "raw", "hit"),
    [
        (Point(x=46, y=100), Point(x=24, y=1319 / 45), True),
        (Point(x=61, y=137), Point(x=1377 / 43, y=40), False),
    ],
)
def test_anisotropic_projection_preserves_subpixels_and_exact_box_edges(
    model, raw, hit
):
    frame = _scaled_frame(
        CaptureTransform(
            crop=PixelCrop(x=1, y=1, width=46, height=52),
            model_width=94,
            model_height=186,
            pad_left=3,
            pad_right=5,
            pad_top=2,
            pad_bottom=4,
        )
    )
    point = FrameCoordinates(frame).convert(
        model, "model_pixels", "screenshot_pixels", current=frame
    )
    assert point == raw
    assert (24 <= point.x < 40 and 24 <= point.y < 40) is hit


def test_normalization_does_not_round_an_intermediate_model_pixel():
    frame = _scaled_frame(
        CaptureTransform(
            crop=PixelCrop(x=0, y=0, width=30, height=30),
            model_width=3,
            model_height=3,
        )
    )
    coords = FrameCoordinates(frame)
    grid = Normalization(lower=0, upper=1000, denominator=1000)
    normalized, raw = Point(x=100, y=500), Point(x=3, y=15)
    assert coords.convert(normalized, grid, "screenshot_pixels", current=frame) == raw
    assert coords.convert(raw, "screenshot_pixels", grid, current=frame) == normalized


def test_adapter_limit_is_checked_before_rounding_to_model_pixels():
    frame = _scaled_frame(
        CaptureTransform(
            crop=PixelCrop(x=0, y=0, width=3, height=3),
            model_width=11,
            model_height=11,
            pad_left=10,
            pad_top=10,
        )
    )
    grid = Normalization(
        lower=0, upper=nextafter(11, 0), denominator=11, upper_inclusive=True
    )
    # 10 + x / 3 lies strictly between the adapter limit and the padding cut.
    raw = Point(x=nextafter(3, 0), y=0)
    with pytest.raises(ValueError, match="outside adapter interval"):
        FrameCoordinates(frame).convert(raw, "screenshot_pixels", grid, current=frame)


def test_output_stays_inside_half_open_desktop_when_no_closer_float_fits():
    frame = _scaled_frame(
        CaptureTransform(
            crop=PixelCrop(x=0, y=0, width=3, height=3),
            model_width=3,
            model_height=3,
        ),
        width=3,
        height=3,
    ).model_copy(update={"origin_x": 0.0, "logical_width": nextafter(1, inf)})
    coords = FrameCoordinates(frame)
    raw = Point(x=nextafter(3, 0), y=0)
    desktop = coords.convert(raw, "screenshot_pixels", "desktop_logical", current=frame)
    assert desktop.x == 1
    back = coords.convert(
        desktop, "desktop_logical", "screenshot_pixels", current=frame
    )
    assert back.x < 3


def test_normalized_output_round_trips_at_nonrepresentable_padding_edges():
    frame = _scaled_frame(
        CaptureTransform(
            crop=PixelCrop(x=0, y=0, width=3, height=3),
            model_width=10,
            model_height=10,
            pad_left=3,
            pad_bottom=2,
        )
    )
    grid = Normalization(lower=0, upper=1, denominator=1)
    coords = FrameCoordinates(frame)
    raw = Point(x=0, y=nextafter(3, 0))
    normalized = coords.convert(raw, "screenshot_pixels", grid, current=frame)
    assert normalized == Point(x=nextafter(0.3, inf), y=nextafter(0.8, 0))
    recovered = coords.convert(normalized, grid, "screenshot_pixels", current=frame)
    assert 0 <= recovered.x < 1
    assert recovered.y == raw.y
