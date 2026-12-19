"""Exercise capture and encoding with synthetic displays and in-memory pixels."""

import base64
import sys
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from mss.screenshot import ScreenShot
from PIL import Image

from deskagent.perception import screenshot
from deskagent.perception.coordinates import FrameCoordinates, StaleFrameError
from deskagent.perception.screenshot import (
    CaptureError,
    Display,
    FrameTiming,
    MSSBackend,
    ScreenCapture,
    summarize,
)
from deskagent.schemas.action import Point
from deskagent.schemas.observation import CaptureTransform, LogicalBounds, PixelCrop


def bounds(x: int, y: int, width: int, height: int) -> LogicalBounds:
    return LogicalBounds(x=x, y=y, width=width, height=height)


PRIMARY = Display("primary", bounds(0, 0, 6, 4), True)
LEFT = Display("left", bounds(-8, -2, 8, 6), False)


class SyntheticBackend:
    """Return distinct 1× and 1.5× BGRA rasters with known pixel coordinates."""

    def __init__(self) -> None:
        self.layout: tuple[Display, ...] = (LEFT, PRIMARY)
        self.grabs: list[LogicalBounds] = []
        self.blank = False

    def displays(self) -> tuple[Display, ...]:
        return self.layout

    def grab(self, region: LogicalBounds) -> ScreenShot:
        self.grabs.append(region)
        if region.x < 0:
            scale, display = 1.5, LEFT
            blue = 40
        else:
            scale, display = 1.0, PRIMARY
            blue = 90
        left = int((region.x - display.bounds.x) * scale)
        top = int((region.y - display.bounds.y) * scale)
        width, height = int(region.width * scale), int(region.height * scale)
        pixels = bytearray(4 * width * height)
        if not self.blank:
            for y in range(height):
                for x in range(width):
                    index = (y * width + x) * 4
                    red, green = (left + x + 1) * 12, (top + y + 1) * 16
                    pixels[index : index + 4] = bytes((blue, green, red, 255))
        return ScreenShot.from_size(pixels, width, height)


@pytest.mark.parametrize(
    ("display_id", "region", "expected_id", "logical", "size", "first_pixel"),
    [
        (None, None, "primary", PRIMARY.bounds, (6, 4), (12, 16, 90)),
        ("left", None, "left", LEFT.bounds, (12, 9), (12, 16, 40)),
        (
            "left",
            bounds(-6, 0, 4, 2),
            "left",
            bounds(-6, 0, 4, 2),
            (6, 3),
            (48, 64, 40),
        ),
    ],
)
def test_capture_uses_selected_display_and_global_region(
    display_id, region, expected_id, logical, size, first_pixel
) -> None:
    backend = SyntheticBackend()
    capture = ScreenCapture(backend, wall_clock=lambda: 1234.5)
    frame = capture.capture(display_id=display_id, region=region)

    obs = frame.observation
    assert obs.display_id == expected_id
    assert (obs.origin_x, obs.origin_y) == (logical.x, logical.y)
    assert (obs.logical_width, obs.logical_height) == (logical.width, logical.height)
    assert (obs.pixel_width, obs.pixel_height) == size
    assert (obs.captured_at, obs.capture_ms) == (1234.5, frame.timing.capture_ms)
    assert backend.grabs == [logical]
    assert capture.current_observation() == obs
    assert capture.resolve(obs.image_ref) == frame.encoded
    with Image.open(BytesIO(frame.encoded)) as image:
        assert (image.format, image.size) == ("PNG", size)
        assert image.getpixel((0, 0)) == first_pixel
    prefix, payload = frame.data_url().split(",", 1)
    assert prefix == "data:image/png;base64"
    assert base64.b64decode(payload, validate=True) == frame.encoded


def test_model_image_matches_observed_crop_and_padding() -> None:
    transform = CaptureTransform(
        crop=PixelCrop(x=2, y=1, width=3, height=2),
        model_width=6,
        model_height=5,
        pad_left=1,
        pad_right=2,
        pad_top=2,
        pad_bottom=1,
    )
    frame = ScreenCapture(SyntheticBackend()).capture(transform=transform)
    assert frame.observation.capture_transform == transform
    assert (frame.observation.pixel_width, frame.observation.pixel_height) == (6, 4)
    with Image.open(BytesIO(frame.encoded)) as image:
        assert image.size == (6, 5)
        assert image.getpixel((1, 2)) == (36, 32, 90)
        assert image.getpixel((3, 3)) == (60, 48, 90)


def test_window_consumer_can_map_a_region_until_the_next_capture() -> None:
    capture = ScreenCapture(SyntheticBackend())
    region = bounds(-6, 0, 4, 2)
    transform = CaptureTransform(
        crop=PixelCrop(x=1, y=0, width=4, height=3),
        model_width=10,
        model_height=8,
        pad_left=1,
        pad_right=1,
        pad_top=1,
        pad_bottom=1,
    )
    frame = capture.capture(display_id="left", region=region, transform=transform)
    mapper = FrameCoordinates(frame.observation)
    model_point = Point(x=5, y=4)
    current = capture.current_observation()
    desktop_point = mapper.convert(
        model_point, "model_pixels", "desktop_logical", current=current
    )
    assert desktop_point == Point(x=-4, y=1)
    assert (
        mapper.convert(
            desktop_point, "desktop_logical", "model_pixels", current=current
        )
        == model_point
    )

    capture.capture(display_id="left", region=region, transform=transform)
    with pytest.raises(StaleFrameError):
        mapper.convert(
            model_point,
            "model_pixels",
            "desktop_logical",
            current=capture.current_observation(),
        )


def test_jpeg_thumbnail_preserves_aspect_and_records_the_model_size() -> None:
    frame = ScreenCapture(SyntheticBackend()).capture(max_side=3, image_format="JPEG")
    transform = frame.observation.capture_transform
    assert transform is not None
    assert (transform.model_width, transform.model_height) == (3, 2)
    with Image.open(BytesIO(frame.encoded)) as image:
        assert (image.format, image.size) == ("JPEG", (3, 2))
    prefix, payload = frame.data_url().split(",", 1)
    assert prefix == "data:image/jpeg;base64"
    assert base64.b64decode(payload, validate=True) == frame.encoded


@pytest.mark.parametrize(
    ("display_id", "region", "code"),
    [
        ("removed", None, "DISPLAY_NOT_FOUND"),
        ("left", bounds(-2, 0, 4, 2), "INVALID_REGION"),
        (None, bounds(6, 0, 1, 1), "INVALID_REGION"),
        (None, LogicalBounds(x=0.5, y=0, width=1, height=1), "INVALID_REGION"),
    ],
)
def test_invalid_capture_area_is_rejected_before_grab(display_id, region, code) -> None:
    backend = SyntheticBackend()
    with pytest.raises(CaptureError) as error:
        ScreenCapture(backend).capture(display_id=display_id, region=region)
    assert error.value.code == code
    assert not backend.grabs


def test_new_observation_retires_old_image_handle_even_for_identical_pixels() -> None:
    capture = ScreenCapture(SyntheticBackend())
    first, second = capture.observe(), capture.observe()
    assert first.frame_id != second.frame_id
    assert first.image_ref != second.image_ref
    assert capture.current_observation() == second
    with pytest.raises(CaptureError) as error:
        capture.resolve(first.image_ref)
    assert error.value.code == "STALE_FRAME"


def test_blank_frame_invalidates_the_previous_observation() -> None:
    backend = SyntheticBackend()
    capture = ScreenCapture(backend)
    first = capture.observe()
    backend.blank = True
    with pytest.raises(CaptureError) as error:
        capture.capture()
    assert error.value.code == "BLANK_FRAME"
    with pytest.raises(CaptureError) as stale:
        capture.resolve(first.image_ref)
    assert stale.value.code == "STALE_FRAME"


@pytest.mark.parametrize("change", ["remove", "move", "mode"])
def test_display_change_invalidates_current_image(change: str) -> None:
    backend = SyntheticBackend()
    capture = ScreenCapture(backend)
    frame = capture.capture(display_id="left")
    if change == "remove":
        backend.layout = (PRIMARY,)
    elif change == "move":
        backend.layout = (replace(LEFT, bounds=bounds(6, 0, 8, 6)), PRIMARY)
    else:
        backend.layout = (replace(LEFT, rotation_degrees=90), PRIMARY)
    with pytest.raises(CaptureError) as error:
        capture.current_observation()
    assert error.value.code == "DISPLAY_CHANGED"
    with pytest.raises(CaptureError) as stale:
        capture.resolve(frame.observation.image_ref)
    assert stale.value.code == "STALE_FRAME"
    if change == "remove":
        with pytest.raises(CaptureError) as unavailable:
            capture.capture(display_id="left")
        assert unavailable.value.code == "DISPLAY_NOT_FOUND"


def test_hotplug_during_grab_prevents_publishing_the_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = SyntheticBackend()
    grab = backend.grab

    def unplug(region: LogicalBounds) -> ScreenShot:
        shot = grab(region)
        backend.layout = (PRIMARY,)
        return shot

    monkeypatch.setattr(backend, "grab", unplug)
    capture = ScreenCapture(backend)
    with pytest.raises(CaptureError) as error:
        capture.capture(display_id="left")
    assert error.value.code == "DISPLAY_CHANGED"
    with pytest.raises(CaptureError):
        capture.current_observation()


def test_raw_crop_outside_the_captured_region_is_rejected() -> None:
    transform = CaptureTransform(
        crop=PixelCrop(x=2, y=0, width=2, height=2), model_width=2, model_height=2
    )
    with pytest.raises(CaptureError) as error:
        ScreenCapture(SyntheticBackend()).capture(
            region=bounds(0, 0, 3, 2), transform=transform
        )
    assert error.value.code == "INVALID_TRANSFORM"


def test_measure_counts_every_attempt_and_keeps_stage_timings_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now_ns = 0
    # Each successful capture also spends 1 ms reading topology before and after.
    grab_times_ms = iter([None] + [8] * 49 + [48] + [58] * 46 + [118] * 2 + [None])

    class TimedBackend(SyntheticBackend):
        def displays(self) -> tuple[Display, ...]:
            nonlocal now_ns
            now_ns += 1_000_000
            return super().displays()

        def grab(self, region: LogicalBounds) -> ScreenShot:
            nonlocal now_ns
            duration = next(grab_times_ms)
            if duration is None:
                raise PermissionError("sensitive OS diagnostic")
            now_ns += duration * 1_000_000
            return super().grab(region)

    resize = Image.Image.resize
    save = Image.Image.save

    def timed_resize(image, *args, **kwargs):
        nonlocal now_ns
        now_ns += 7_000_000
        return resize(image, *args, **kwargs)

    def timed_save(image, *args, **kwargs):
        nonlocal now_ns
        now_ns += 11_000_000
        return save(image, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "resize", timed_resize)
    monkeypatch.setattr(Image.Image, "save", timed_save)
    report = ScreenCapture(TimedBackend(), clock_ns=lambda: now_ns).measure(max_side=3)

    assert report.total == len(report.samples) == 100
    assert (report.successful, report.failed) == (98, 2)
    assert (report.capture_succeeded, report.capture_failed) == (98, 2)
    assert (report.within_limit, report.over_limit) == (50, 48)
    assert (report.p50_ms, report.p95_ms, report.max_ms) == (10, 60, 120)
    successes = report.samples[1:-1]
    assert [s.capture_ms for s in successes] == [10] * 49 + [50] + [60] * 46 + [120] * 2
    assert all((s.resize_ms, s.encode_ms, s.error) == (7, 11, None) for s in successes)
    for failed in (report.samples[0], report.samples[-1]):
        assert failed.error == "PERMISSION_DENIED"
        assert failed.failed_stage == "capture"
        assert failed.capture_ms == 1
        assert failed.resize_ms is None and failed.encode_ms is None


def test_capture_latency_includes_slow_grab_followed_by_encode_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now_ns = 0
    grab_times_ms = iter([111] + [9] * 99)

    class TimedBackend(SyntheticBackend):
        def grab(self, region: LogicalBounds) -> ScreenShot:
            nonlocal now_ns
            now_ns += next(grab_times_ms) * 1_000_000
            return super().grab(region)

    save = Image.Image.save
    first_encode = True

    def fail_first_save(image, *args, **kwargs):
        nonlocal first_encode
        if first_encode:
            first_encode = False
            raise OSError("synthetic encoder error")
        return save(image, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", fail_first_save)
    report = ScreenCapture(TimedBackend(), clock_ns=lambda: now_ns).measure()
    assert (report.max_ms, report.p50_ms, report.p95_ms) == (111, 9, 9)
    assert (report.within_limit, report.over_limit) == (99, 1)
    assert (report.total, report.capture_succeeded, report.usable) == (100, 100, 99)
    assert (report.successful, report.failed) == (99, 1)
    assert (report.capture_failed, report.resize_failed) == (0, 0)
    assert (report.encode_failed, report.delivery_failed) == (1, 0)
    first = report.samples[0]
    assert first.capture_ms == 111
    assert (first.failed_stage, first.error) == ("encode", "ENCODE_FAILED")
    assert all(sample.failed_stage is None for sample in report.samples[1:])


def test_all_grabs_failing_leaves_capture_percentiles_undefined(monkeypatch) -> None:
    backend = SyntheticBackend()
    monkeypatch.setattr(backend, "grab", Mock(side_effect=PermissionError()))
    report = ScreenCapture(backend).measure(count=2)
    assert (report.capture_failed, report.capture_succeeded, report.usable) == (2, 0, 0)
    assert (report.max_ms, report.p50_ms, report.p95_ms) == (None, None, None)
    assert (report.within_limit, report.over_limit) == (0, 0)


def test_invalid_grab_buffer_is_counted_as_a_capture_failure(monkeypatch) -> None:
    backend = SyntheticBackend()
    short_buffer = ScreenShot.from_size(bytearray(4), 3, 2)
    monkeypatch.setattr(backend, "grab", Mock(return_value=short_buffer))
    report = ScreenCapture(backend).measure(count=1)
    first = report.samples[0]
    assert (first.error, first.failed_stage) == ("CAPTURE_FAILED", "capture")
    assert first.resize_ms is None and first.encode_ms is None
    assert report.capture_succeeded == 0
    assert (report.capture_failed, report.resize_failed) == (1, 0)


def test_four_field_samples_remain_usable_to_recompute_capture_statistics() -> None:
    report = summarize(
        (
            FrameTiming(75, 1, 2, "ENCODE_FAILED"),
            FrameTiming(3, None, None, "CAPTURE_FAILED"),
            FrameTiming(4, 1, None, "RESIZE_FAILED"),
            FrameTiming(6, 1, None, "INVALID_FRAME_METADATA"),
            FrameTiming(8, 1, 2, None),
        )
    )
    assert report.capture_succeeded == 4
    assert report.usable == 1
    assert (report.capture_failed, report.encode_failed) == (1, 1)
    assert (report.resize_failed, report.delivery_failed) == (1, 1)
    assert (report.max_ms, report.p50_ms, report.p95_ms) == (75, 6, 75)


def test_failed_encoding_is_recorded_and_publishes_no_observation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now_ns = 0
    capture = ScreenCapture(SyntheticBackend(), clock_ns=lambda: now_ns)
    first = capture.observe()

    def failed_save(*args, **kwargs):
        nonlocal now_ns
        now_ns += 17_000_000
        raise OSError("private path")

    monkeypatch.setattr(Image.Image, "save", failed_save)
    report = capture.measure(count=1)
    assert (report.failed, report.total, report.successful) == (1, 1, 0)
    assert (report.max_ms, report.p50_ms, report.p95_ms) == (0, 0, 0)
    sample = report.samples[0]
    assert sample.error == "ENCODE_FAILED"
    assert (sample.capture_ms, sample.resize_ms, sample.encode_ms) == (0, 0, 17)
    with pytest.raises(CaptureError) as retired:
        capture.resolve(first.image_ref)
    assert retired.value.code == "STALE_FRAME"


@pytest.fixture
def native_mocks(monkeypatch: pytest.MonkeyPatch):
    """Replace both OS boundaries before constructing a native backend."""
    main = dict(left=0, top=0, width=6, height=4)
    left = dict(left=-8, top=-2, width=8, height=6)
    combined = dict(left=-8, top=-2, width=14, height=6)
    factory = MagicMock()
    mss = factory.return_value.__enter__.return_value
    mss.monitors = [combined, left, main]
    mss.grab.return_value = ScreenShot(bytearray(range(6 * 4 * 4)), main)
    monkeypatch.setattr(screenshot, "MSS", factory)

    quartz = Mock()
    quartz.CGGetActiveDisplayList.return_value = (0, (7, 19), 2)
    quartz.CGMainDisplayID.return_value = 7
    quartz.CGDisplayRotation.return_value = 0
    quartz.CGDisplayCopyDisplayMode.side_effect = {7: "main", 19: "left"}.__getitem__
    quartz.CGDisplayModeGetPixelWidth.side_effect = {"main": 6, "left": 12}.__getitem__
    quartz.CGDisplayModeGetPixelHeight.side_effect = {"main": 4, "left": 9}.__getitem__

    def rectangle(display_id: int):
        geometry = {7: main, 19: left}[display_id]
        return SimpleNamespace(
            origin=SimpleNamespace(x=geometry["left"], y=geometry["top"]),
            size=SimpleNamespace(width=geometry["width"], height=geometry["height"]),
        )

    quartz.CGDisplayBounds.side_effect = rectangle
    quartz.CGPreflightScreenCaptureAccess.return_value = True
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    return mss, quartz


@pytest.fixture
def authorized_backend(native_mocks) -> MSSBackend:
    """Allow fixture reads for one synthetic, owned desktop session."""
    return MSSBackend(current_session=lambda region: "fixture-lease")


@pytest.mark.parametrize("operation", ["displays", "grab"])
def test_mss_denies_access_without_session_before_touching_os(
    native_mocks, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    quartz_lookup = Mock(side_effect=AssertionError("unauthorized Quartz access"))
    monkeypatch.setattr(screenshot, "import_module", quartz_lookup)
    backend = MSSBackend()
    with pytest.raises(CaptureError, match="SESSION_REQUIRED"):
        if operation == "displays":
            backend.displays()
        else:
            backend.grab(PRIMARY.bounds)
    screenshot.MSS.assert_not_called()
    quartz_lookup.assert_not_called()


def test_mss_rejects_a_superseded_expected_lease_before_os_checks(native_mocks):
    _, quartz = native_mocks
    backend = MSSBackend(current_session=lambda area: "new-lease")
    with pytest.raises(CaptureError, match="SESSION_CHANGED"):
        backend.displays(expected_session="old-lease")
    with pytest.raises(CaptureError, match="SESSION_CHANGED"):
        backend.grab(PRIMARY.bounds, expected_session="old-lease")
    quartz.CGPreflightScreenCaptureAccess.assert_not_called()
    screenshot.MSS.assert_not_called()


def test_mss_reports_missing_quartz_as_backend_unavailable(
    authorized_backend, monkeypatch
):
    monkeypatch.setattr(
        screenshot, "import_module", Mock(side_effect=ModuleNotFoundError)
    )
    with pytest.raises(CaptureError, match="BACKEND_UNAVAILABLE"):
        authorized_backend.check_access(PRIMARY.bounds)
    report = ScreenCapture(authorized_backend).measure(count=2)
    assert report.total == report.capture_failed == 2
    assert all(sample.error == "BACKEND_UNAVAILABLE" for sample in report.samples)
    screenshot.MSS.assert_not_called()


def test_mss_checks_authorized_region_before_grabbing(native_mocks) -> None:
    mss, quartz = native_mocks
    current = Mock(side_effect=lambda area: "lease" if area == LEFT.bounds else None)
    backend = MSSBackend(current_session=current)
    with pytest.raises(CaptureError, match="SESSION_REQUIRED"):
        backend.grab(PRIMARY.bounds)
    quartz.CGPreflightScreenCaptureAccess.assert_not_called()
    mss.grab.assert_not_called()
    assert backend.grab(LEFT.bounds).raw == mss.grab.return_value.raw
    assert all(call.args == (LEFT.bounds,) for call in current.call_args_list[1:])


def test_mss_discards_topology_if_lease_changes_during_enumeration(native_mocks):
    _, quartz = native_mocks
    current = Mock(return_value="lease-1")

    def change_owner() -> int:
        current.return_value = "lease-2"
        return 7

    quartz.CGMainDisplayID.side_effect = change_owner
    with pytest.raises(CaptureError, match="SESSION_CHANGED"):
        MSSBackend(current_session=current).displays()
    assert all(call.args == (None,) for call in current.call_args_list)


@pytest.mark.parametrize("revocation", ["release", "replace", "region", "permission"])
def test_mss_revocation_invalidates_cached_image(native_mocks, revocation):
    mss, quartz = native_mocks
    current = Mock(return_value="lease-1")
    service = ScreenCapture(MSSBackend(current_session=current))
    obs = service.observe()
    assert service.resolve(obs.image_ref)
    if revocation == "release":
        current.return_value = None
    elif revocation == "replace":
        current.return_value = "lease-2"
    elif revocation == "region":
        # Enumeration is still authorized, but the pixels of this window are not.
        current.side_effect = lambda area: "lease-1" if area is None else None
    else:
        quartz.CGPreflightScreenCaptureAccess.return_value = False
    with pytest.raises(CaptureError):
        service.resolve(obs.image_ref)
    current.side_effect = None
    current.return_value = "lease-3"
    quartz.CGPreflightScreenCaptureAccess.return_value = True
    with pytest.raises(CaptureError, match="STALE_FRAME"):
        service.current_observation()
    with pytest.raises(CaptureError, match="STALE_FRAME"):
        service.resolve(obs.image_ref)
    assert mss.grab.call_count == 1


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ("release", "SESSION_REQUIRED"),
        ("replace", "SESSION_CHANGED"),
        ("permission", "PERMISSION_DENIED"),
    ],
)
def test_mss_measure_discards_frame_on_revocation_during_grab(
    native_mocks, change, code
):
    mss, quartz = native_mocks
    current = Mock(return_value="lease-1")
    service = ScreenCapture(MSSBackend(current_session=current))

    def revoke(region):
        if change == "permission":
            quartz.CGPreflightScreenCaptureAccess.return_value = False
        else:
            current.return_value = None if change == "release" else "lease-2"
        return mss.grab.return_value

    mss.grab.side_effect = revoke
    report = service.measure(count=1)
    assert report.total == report.failed == 1
    assert report.samples[0].error == code
    assert report.samples[0].encode_ms is None
    mss.grab.assert_called_once()
    with pytest.raises(CaptureError, match="STALE_FRAME"):
        service.current_observation()


def test_mss_discards_encoded_frame_if_session_changes_before_delivery(
    native_mocks, monkeypatch
):
    mss, _ = native_mocks
    current = Mock(return_value="lease-1")
    service = ScreenCapture(MSSBackend(current_session=current))
    save = Image.Image.save

    def save_then_change_owner(image, *args, **kwargs):
        save(image, *args, **kwargs)
        current.return_value = "lease-2"

    monkeypatch.setattr(Image.Image, "save", save_then_change_owner)
    report = service.measure(count=1)
    assert report.total == report.capture_succeeded == report.delivery_failed == 1
    assert report.usable == report.encode_failed == 0
    assert report.samples[0].error == "SESSION_CHANGED"
    assert report.samples[0].failed_stage == "delivery"
    assert report.samples[0].encode_ms is not None
    mss.grab.assert_called_once()
    with pytest.raises(CaptureError, match="STALE_FRAME"):
        service.current_observation()


@pytest.mark.parametrize(
    ("change", "code"),
    [("permission", "PERMISSION_DENIED"), ("replace", "SESSION_CHANGED")],
)
def test_mss_measure_stops_on_authorization_loss_between_attempts(
    native_mocks, monkeypatch, change, code
):
    mss, quartz = native_mocks
    current = Mock(return_value="lease-1")
    service = ScreenCapture(MSSBackend(current_session=current))
    capture_one = service._capture
    handles = []

    def revoke_after_first_frame(*args, **kwargs):
        frame = capture_one(*args, **kwargs)
        handles.append(frame.observation.image_ref)
        if change == "permission":
            quartz.CGPreflightScreenCaptureAccess.return_value = False
        else:
            current.return_value = "lease-2"
        return frame

    monkeypatch.setattr(service, "_capture", revoke_after_first_frame)
    report = service.measure(count=100)
    assert (report.total, report.usable, report.capture_failed) == (2, 1, 1)
    assert [sample.error for sample in report.samples] == [None, code]
    assert len(handles) == 1
    mss.grab.assert_called_once()
    with pytest.raises(CaptureError, match="STALE_FRAME"):
        service.resolve(handles[0])


def test_mss_enumeration_binds_quartz_ids_by_bounds_and_reports_mode_changes(
    native_mocks, authorized_backend
) -> None:
    _, quartz = native_mocks
    adapter = authorized_backend
    displays = {display.display_id: display for display in adapter.displays()}
    assert set(displays) == {"7", "19"}
    assert displays["7"].bounds == PRIMARY.bounds and displays["7"].is_primary
    assert displays["19"].bounds == LEFT.bounds and not displays["19"].is_primary
    quartz.CGDisplayModeGetPixelWidth.side_effect = {"main": 6, "left": 16}.__getitem__
    changed = {display.display_id: display for display in adapter.displays()}
    assert displays["19"].mode_pixel_size == (12, 9)
    assert changed["19"].mode_pixel_size == (16, 9)
    assert changed["7"] == displays["7"]


def test_mss_rotated_monitor_retains_quartz_global_bounds(
    native_mocks, authorized_backend
) -> None:
    mss, quartz = native_mocks
    quartz.CGDisplayRotation.side_effect = {7: 0.0, 19: 90.0}.__getitem__
    # MSS 10.2 swaps width and height in its monitor list for ±90° rotations.
    mss.monitors[1] = dict(left=-8, top=-2, width=6, height=8)
    displays = {
        display.display_id: display for display in authorized_backend.displays()
    }
    assert displays["19"].bounds == LEFT.bounds


def test_mss_ambiguous_monitor_origins_prevent_capture(
    native_mocks, authorized_backend
) -> None:
    mss, _ = native_mocks
    mss.monitors[1].update(left=0, top=0)
    with pytest.raises(CaptureError) as error:
        ScreenCapture(authorized_backend).capture(display_id="19")
    assert error.value.code == "DISPLAY_CHANGED"
    mss.grab.assert_not_called()


def test_mss_grab_uses_negative_logical_region_and_checks_recording_permission(
    native_mocks, authorized_backend
) -> None:
    mss, quartz = native_mocks
    backend = authorized_backend
    region = bounds(-6, 0, 4, 2)
    assert backend.grab(region).raw == mss.grab.return_value.raw
    mss.grab.assert_called_once_with(dict(left=-6, top=0, width=4, height=2))
    quartz.CGPreflightScreenCaptureAccess.return_value = False
    with pytest.raises(CaptureError) as error:
        backend.grab(region)
    assert error.value.code == "PERMISSION_DENIED"
    assert mss.grab.call_count == 1


def test_display_removed_during_native_enumeration_is_reported(
    native_mocks, authorized_backend
) -> None:
    _, quartz = native_mocks
    quartz.CGDisplayBounds.return_value = SimpleNamespace(
        origin=SimpleNamespace(x=0.0, y=0.0), size=SimpleNamespace(width=0, height=0)
    )
    quartz.CGDisplayBounds.side_effect = None
    with pytest.raises(CaptureError) as error:
        ScreenCapture(authorized_backend).capture()
    assert error.value.code == "DISPLAY_CHANGED"


def test_uniform_model_content_is_rejected_before_padding() -> None:
    transform = CaptureTransform(
        crop=PixelCrop(x=2, y=1, width=1, height=1),
        model_width=3,
        model_height=3,
        pad_left=1,
        pad_right=1,
        pad_top=1,
        pad_bottom=1,
    )
    with pytest.raises(CaptureError) as error:
        ScreenCapture(SyntheticBackend()).capture(transform=transform)
    assert error.value.code == "BLANK_FRAME"


def test_failed_pillow_resize_is_counted_and_next_frame_is_measured(
    monkeypatch,
) -> None:
    resize = Image.Image.resize
    attempts = 0

    def fail_first(image, *args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("synthetic resize error")
        return resize(image, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "resize", fail_first)
    report = ScreenCapture(SyntheticBackend()).measure(count=2, max_side=3)
    first, second = report.samples
    assert first.error == "RESIZE_FAILED"
    assert first.failed_stage == "resize"
    assert report.capture_succeeded == 2
    assert (report.resize_failed, report.encode_failed) == (1, 0)
    assert first.resize_ms is not None and first.encode_ms is None
    assert second.error is None and report.successful == 1


def test_invalid_frame_metadata_counts_as_a_failure_and_retires_previous_image() -> (
    None
):
    backend = SyntheticBackend()
    service = ScreenCapture(backend)
    previous = service.observe()
    backend.layout = (replace(PRIMARY, display_id="invalid synthetic id"), LEFT)
    report = service.measure(count=2)
    assert (report.failed, report.total) == (2, 2)
    assert report.capture_succeeded == 2
    assert (report.delivery_failed, report.resize_failed) == (2, 0)
    assert all(s.failed_stage == "delivery" for s in report.samples)
    assert all(s.error == "INVALID_FRAME_METADATA" for s in report.samples)
    with pytest.raises(CaptureError) as error:
        service.resolve(previous.image_ref)
    assert error.value.code == "STALE_FRAME"


@pytest.mark.parametrize("failure", [RuntimeError, AssertionError])
def test_failed_enumeration_permanently_retires_frame(monkeypatch, failure) -> None:
    backend = SyntheticBackend()
    service = ScreenCapture(backend)
    frame = service.observe()
    with monkeypatch.context() as patch:
        patch.setattr(backend, "displays", Mock(side_effect=failure("fixture")))
        with pytest.raises((CaptureError, failure)):
            service.displays()
    with pytest.raises(CaptureError, match="STALE_FRAME"):
        service.resolve(frame.image_ref)


@pytest.mark.parametrize("failure", [RuntimeError, ModuleNotFoundError])
def test_unavailable_enumerator_records_each_attempt(monkeypatch, failure) -> None:
    backend = SyntheticBackend()
    monkeypatch.setattr(backend, "displays", Mock(side_effect=failure("fixture")))
    report = ScreenCapture(backend).measure(count=2)
    assert [s.error for s in report.samples] == ["BACKEND_UNAVAILABLE"] * 2
    assert all(s.resize_ms is None for s in report.samples)
    assert backend.grabs == []


def test_nonuniform_source_remains_valid_in_one_pixel_thumbnail() -> None:
    frame = ScreenCapture(SyntheticBackend()).capture(max_side=1)
    assert frame.timing.error is None
    with Image.open(BytesIO(frame.encoded)) as image:
        assert image.size == (1, 1)


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        ("CGGetActiveDisplayList", ["BACKEND_UNAVAILABLE", "SESSION_CHANGED"]),
        ("CGPreflightScreenCaptureAccess", ["PERMISSION_UNKNOWN"]),
    ],
)
def test_series_binds_lease_before_first_fallible_system_call(
    native_mocks, call, expected
) -> None:
    mss, quartz = native_mocks
    owner = Mock(return_value="first")
    system_call = getattr(quartz, call)

    def fail_in_first_lease(*args):
        if owner.return_value == "first":
            owner.return_value = "replacement"
            raise RuntimeError("fixture")
        return system_call.return_value

    system_call.side_effect = fail_in_first_lease
    report = ScreenCapture(MSSBackend(current_session=owner)).measure(count=100)
    assert [s.error for s in report.samples] == expected
    mss.grab.assert_not_called()


@pytest.mark.parametrize("forward_inventory", [True, False])
def test_native_data_cannot_be_published_through_synthetic_backend(
    native_mocks, authorized_backend, forward_inventory
) -> None:
    mss, _ = native_mocks

    class Forwarder:
        def displays(self):
            if forward_inventory:
                return authorized_backend.displays()
            return (PRIMARY,)

        def grab(self, region):
            return authorized_backend.grab(region)

    service = ScreenCapture(Forwarder())
    with pytest.raises(CaptureError, match="NATIVE_BACKEND_REQUIRED"):
        service.capture()
    with pytest.raises(CaptureError, match="STALE_FRAME"):
        service.current_observation()
    if forward_inventory:
        mss.grab.assert_not_called()


@pytest.mark.parametrize("already_bound", [False, True])
def test_unavailable_session_probe_stops_measure_and_retires_cached_handle(
    native_mocks, monkeypatch, already_bound
):
    mss, _ = native_mocks
    owner = Mock(return_value="initial-lease")
    service = ScreenCapture(MSSBackend(current_session=owner))
    handles = [service.observe().image_ref]

    def unavailable_probe(area):
        # A later check would authorize a different lease.
        owner.side_effect = None
        owner.return_value = "replacement-lease"
        raise RuntimeError("private fixture detail")

    if already_bound:
        capture_one = service._capture

        def fail_probe_after_first_attempt(*args, **kwargs):
            frame = capture_one(*args, **kwargs)
            handles.append(frame.observation.image_ref)
            owner.side_effect = unavailable_probe
            return frame

        monkeypatch.setattr(service, "_capture", fail_probe_after_first_attempt)
    else:
        owner.side_effect = unavailable_probe

    before = mss.grab.call_count
    report = service.measure(count=3 if already_bound else 2)
    expected = [None, "SESSION_UNKNOWN"] if already_bound else ["SESSION_UNKNOWN"]
    assert [sample.error for sample in report.samples] == expected
    assert mss.grab.call_count - before == int(already_bound)
    for handle in handles:
        with pytest.raises(CaptureError, match="STALE_FRAME"):
            service.resolve(handle)


def test_unrecognized_recording_permission_ends_native_series(
    native_mocks, authorized_backend
) -> None:
    mss, quartz = native_mocks
    quartz.CGPreflightScreenCaptureAccess.side_effect = ["unknown", True]
    report = ScreenCapture(authorized_backend).measure(count=2)
    assert [s.error for s in report.samples] == ["PERMISSION_UNKNOWN"]
    mss.grab.assert_not_called()
