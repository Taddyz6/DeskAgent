"""Single-display MSS region capture, in-memory model images and per-attempt timings."""

from base64 import b64encode
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import import_module
from io import BytesIO
from math import ceil
from threading import RLock
from time import perf_counter_ns, time
from typing import Literal, Protocol, TypedDict, Unpack
from uuid import uuid4

from mss import MSS, ScreenShot, ScreenShotError
from PIL import Image
from pydantic import ValidationError

from deskagent.schemas import Observation
from deskagent.schemas.observation import CaptureTransform, LogicalBounds, PixelCrop


@dataclass(frozen=True)
class Display:
    """One session-stable display ID and its global logical rectangle."""

    display_id: str
    bounds: LogicalBounds
    is_primary: bool
    rotation_degrees: float = 0
    mode_pixel_size: tuple[int, int] | None = None  # Backing mode, before rotation.


class _MSSDisplay(Display):
    """Native inventory must go through the session-aware service path."""


class _MSSPixels(ScreenShot):
    """Retain native provenance when an adapter forwards an MSS pixel buffer."""


class CaptureBackend(Protocol):
    """Inject synthetic data here. For real desktop access supply MSSBackend directly."""

    def displays(self) -> tuple[Display, ...]:
        """List individual displays, excluding the virtual desktop union."""
        ...

    def grab(self, region: LogicalBounds) -> ScreenShot:
        """Read exactly the integer-aligned global logical rectangle."""
        ...


CaptureStage = Literal["capture", "resize", "encode", "delivery"]


@dataclass(frozen=True)
class FrameTiming:
    """Monotonic milliseconds for one attempt. Unstarted stages have no duration.

    Supply failed_stage with error on new failed samples. Older four-field
    samples use the known error category or last attempted stage.
    """

    capture_ms: float
    resize_ms: float | None
    encode_ms: float | None
    error: str | None
    failed_stage: CaptureStage | None = None

    def __post_init__(self) -> None:
        if self.error is None:
            if self.failed_stage is not None:
                raise ValueError("failed_stage requires an error")
            return
        if self.failed_stage is not None:
            return
        if self.error == "INVALID_FRAME_METADATA":
            stage = "delivery"
        elif self.error == "CAPTURE_FAILED":
            stage = "capture"
        elif self.encode_ms is not None:
            stage = "encode"
        elif self.resize_ms is not None:
            stage = "resize"
        else:
            stage = "capture"
        object.__setattr__(self, "failed_stage", stage)


class CaptureError(ValueError):
    """A rejected frame or request. Capture attempts attach their stage timings."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code
        self.timing: FrameTiming | None = None


def _mss_rect(region: LogicalBounds) -> dict[str, int]:
    fields = (region.x, region.y, region.width, region.height)
    if not all(value.is_integer() for value in fields):
        raise CaptureError("INVALID_REGION")
    return {
        "left": int(region.x),
        "top": int(region.y),
        "width": int(region.width),
        "height": int(region.height),
    }


class MSSBackend:
    """Darwin capture bound to the caller's live, exclusive desktop session.

    Each enumeration uses a new MSS instance because MSS caches monitor bounds.
    CoreGraphics supplies session display IDs, the primary ID and mode changes.
    The session provider checks ownership and authorization for the exact region
    (None for enumeration), returning a new opaque epoch for each grant or lease.
    A missing provider, expired lease or disallowed region denies access.
    """

    def __init__(
        self,
        *,
        current_session: Callable[[LogicalBounds | None], str | None] | None = None,
    ) -> None:
        self._current_session = current_session

    def _epoch(self, region: LogicalBounds | None) -> str:
        if self._current_session is None:
            raise CaptureError("SESSION_REQUIRED")
        # An external ownership/authorization provider can fail with its own
        # exception type. Its decision is then unknown for this entire run.
        try:
            epoch = self._current_session(region)
        except Exception as exc:
            raise CaptureError("SESSION_UNKNOWN") from exc
        if not isinstance(epoch, str) or not epoch:
            raise CaptureError("SESSION_REQUIRED")
        return epoch

    def check_access(
        self,
        region: LogicalBounds | None = None,
        *,
        expected_session: str | None = None,
    ) -> str:
        """Verify the authorized lease and current non-prompting recording permission."""
        epoch = self._epoch(region)
        if expected_session is not None and epoch != expected_session:
            raise CaptureError("SESSION_CHANGED")
        try:
            quartz = import_module("Quartz")
        except ImportError as exc:
            raise CaptureError("BACKEND_UNAVAILABLE") from exc
        try:
            permission = quartz.CGPreflightScreenCaptureAccess()
        except Exception as exc:
            raise CaptureError("PERMISSION_UNKNOWN") from exc
        if not isinstance(permission, (int, bool)) or permission not in (0, 1):
            raise CaptureError("PERMISSION_UNKNOWN")
        if not permission:
            raise CaptureError("PERMISSION_DENIED")
        if self._epoch(region) != epoch:
            raise CaptureError("SESSION_CHANGED")
        return epoch

    def displays(self, *, expected_session: str | None = None) -> tuple[Display, ...]:
        """Match individual MSS rectangles to current CoreGraphics displays."""
        epoch = self.check_access(expected_session=expected_session)
        quartz = import_module("Quartz")
        with MSS() as session:
            self.check_access(expected_session=epoch)
            monitors = session.monitors[1:]
        error, ids, count = quartz.CGGetActiveDisplayList(len(monitors) + 1, None, None)
        if error or count != len(monitors) or not count:
            raise CaptureError("DISPLAY_CHANGED")

        # Never assign device identity by enumeration index. Mirrored origins are
        # ambiguous for a rectangle-based grab and cannot be captured separately.
        by_origin = {(m["left"], m["top"]): m for m in monitors}
        if len(by_origin) != count:
            raise CaptureError("DISPLAY_CHANGED")
        primary_id = quartz.CGMainDisplayID()
        displays = []
        for display_id in ids:
            rect = quartz.CGDisplayBounds(display_id)
            # CoreGraphics returns CGRectZero if the device has just disappeared.
            if rect.size.width <= 0 or rect.size.height <= 0:
                raise CaptureError("DISPLAY_CHANGED")
            bounds = LogicalBounds(
                x=rect.origin.x,
                y=rect.origin.y,
                width=rect.size.width,
                height=rect.size.height,
            )
            monitor = by_origin.pop((bounds.x, bounds.y), None)
            rotation = quartz.CGDisplayRotation(display_id)
            dimensions = (bounds.width, bounds.height)
            # MSS 10.2 swaps width and height for ±90° in its Darwin listing;
            # CGDisplayBounds itself is already in global desktop orientation.
            if rotation in (90, -90):
                dimensions = dimensions[::-1]
            if monitor is None or (monitor["width"], monitor["height"]) != dimensions:
                raise CaptureError("DISPLAY_CHANGED")
            mode = quartz.CGDisplayCopyDisplayMode(display_id)
            if mode is None:
                raise CaptureError("DISPLAY_CHANGED")
            displays.append(
                _MSSDisplay(
                    display_id=str(display_id),
                    bounds=bounds,
                    is_primary=display_id == primary_id,
                    rotation_degrees=rotation,
                    mode_pixel_size=(
                        quartz.CGDisplayModeGetPixelWidth(mode),
                        quartz.CGDisplayModeGetPixelHeight(mode),
                    ),
                )
            )
        if by_origin:
            raise CaptureError("DISPLAY_CHANGED")
        self.check_access(expected_session=epoch)
        return tuple(displays)

    def grab(
        self, region: LogicalBounds, *, expected_session: str | None = None
    ) -> ScreenShot:
        """Read the authorized area and release pixels only under the same lease."""
        epoch = self.check_access(region, expected_session=expected_session)
        rect = _mss_rect(region)
        with MSS() as session:
            self.check_access(region, expected_session=epoch)
            shot = session.grab(rect)
        self.check_access(region, expected_session=epoch)
        return _MSSPixels(shot.raw, rect, size=shot.size)


@dataclass(frozen=True, repr=False)
class CapturedFrame:
    """One observation and its encoded, transformed model image in memory."""

    observation: Observation
    encoded: bytes
    timing: FrameTiming
    _url: str

    def data_url(self) -> str:
        """Return the PNG or JPEG data URL prepared in the encode stage."""
        return self._url


@dataclass(frozen=True)
class CaptureReport:
    """Ordered attempts and successful capture-stage latency (nearest-rank, ms)."""

    samples: tuple[FrameTiming, ...]
    successful: int
    within_limit: int
    over_limit: int
    max_ms: float | None
    p50_ms: float | None
    p95_ms: float | None

    @property
    def usable(self) -> int:
        """Number of frames delivered after all stages succeeded."""
        return self.successful

    @property
    def capture_succeeded(self) -> int:
        """Number of completed captures, including downstream failures."""
        return self.within_limit + self.over_limit

    @property
    def capture_failed(self) -> int:
        """Number of attempts rejected in the capture stage."""
        return self.total - self.capture_succeeded

    @property
    def resize_failed(self) -> int:
        """Number of captured frames rejected while preparing the model image."""
        return sum(sample.failed_stage == "resize" for sample in self.samples)

    @property
    def encode_failed(self) -> int:
        """Number of captured frames rejected during image or data URL encoding."""
        return sum(sample.failed_stage == "encode" for sample in self.samples)

    @property
    def delivery_failed(self) -> int:
        """Number of captured frames rejected during metadata or delivery checks."""
        return sum(sample.failed_stage == "delivery" for sample in self.samples)

    @property
    def total(self) -> int:
        """Number of attempts, including failures."""
        return len(self.samples)

    @property
    def failed(self) -> int:
        """Number of attempts that produced no usable frame."""
        return self.total - self.successful


def summarize(samples: Sequence[FrameTiming]) -> CaptureReport:
    """Compute ≤50 ms counts and latency percentiles over completed captures."""
    samples = tuple(samples)
    values = sorted(
        sample.capture_ms for sample in samples if sample.failed_stage != "capture"
    )
    size = len(values)
    within = sum(value <= 50 for value in values)
    return CaptureReport(
        samples,
        sum(sample.error is None for sample in samples),
        within,
        size - within,
        values[-1] if size else None,
        values[ceil(0.50 * size) - 1] if size else None,
        values[ceil(0.95 * size) - 1] if size else None,
    )


class CaptureOptions(TypedDict, total=False):
    """Capture settings which may also be held fixed for a measurement run."""

    display_id: str | None
    region: LogicalBounds | None
    transform: CaptureTransform | None
    max_side: int | None
    image_format: Literal["PNG", "JPEG"]


def _select_area(
    layout: tuple[Display, ...], display_id: str | None, region: LogicalBounds | None
) -> tuple[Display, LogicalBounds]:
    if display_id is None:
        display = next((d for d in layout if d.is_primary), None)
    else:
        display = next((d for d in layout if d.display_id == display_id), None)
    if display is None:
        raise CaptureError("DISPLAY_NOT_FOUND")
    screen = display.bounds
    area = region if region is not None else screen
    _mss_rect(area)
    if (
        area.x < screen.x
        or area.y < screen.y
        or area.x + area.width > screen.x + screen.width
        or area.y + area.height > screen.y + screen.height
    ):
        raise CaptureError("INVALID_REGION")
    return display, area


def _model_image(
    shot: ScreenShot,
    transform: CaptureTransform | None,
    max_side: int | None,
) -> tuple[Image.Image, CaptureTransform | None]:
    width, height = shot.size
    image = Image.frombytes("RGB", shot.size, shot.raw, "raw", "BGRX")
    longest = max(width, height)
    if max_side is not None and longest > max_side:
        transform = CaptureTransform(
            crop=PixelCrop(x=0, y=0, width=width, height=height),
            model_width=max(1, round(width * max_side / longest)),
            model_height=max(1, round(height * max_side / longest)),
        )
    size = inner = image.size
    if transform is not None:
        size = (transform.model_width, transform.model_height)
        crop = transform.crop
        if crop.x + crop.width > width or crop.y + crop.height > height:
            raise CaptureError("INVALID_TRANSFORM")
        if (
            Image.MAX_IMAGE_PIXELS is not None
            and size[0] * size[1] > Image.MAX_IMAGE_PIXELS
        ):
            raise CaptureError("INVALID_TRANSFORM")
        if (crop.width, crop.height) != image.size:
            image = image.crop(
                (crop.x, crop.y, crop.x + crop.width, crop.y + crop.height)
            )
        inner = (
            size[0] - transform.pad_left - transform.pad_right,
            size[1] - transform.pad_top - transform.pad_bottom,
        )
    # Judge the source crop. Downsampling can flatten a valid multicolour region.
    if image.getcolors(maxcolors=1) is not None:
        raise CaptureError("BLANK_FRAME")
    if image.size != inner:
        image = image.resize(inner, Image.Resampling.LANCZOS)
    if transform is not None and image.size != size:
        padded = Image.new("RGB", size)
        padded.paste(image, (transform.pad_left, transform.pad_top))
        image = padded
    return image, transform


def _encode(
    image: Image.Image, image_format: Literal["PNG", "JPEG"]
) -> tuple[bytes, str]:
    with BytesIO() as stream:
        image.save(stream, format=image_format)
        encoded = stream.getvalue()
    payload = b64encode(encoded).decode("ascii")
    return encoded, f"data:image/{image_format.lower()};base64,{payload}"


@contextmanager
def _stage(
    clock_ns: Callable[[], int], durations: dict[str, float], name: str
) -> Iterator[None]:
    start = clock_ns()
    try:
        yield
    except CaptureError:
        raise
    except (OSError, ValueError, ScreenShotError) as exc:
        if name == "capture" and isinstance(exc, PermissionError):
            raise CaptureError("PERMISSION_DENIED") from exc
        raise CaptureError(f"{name.upper()}_FAILED") from exc
    finally:
        durations[name] = (clock_ns() - start) / 1_000_000


@contextmanager
def _backend_errors() -> Iterator[None]:
    """Translate expected system/backend failures, preserving error categories."""
    try:
        yield
    except CaptureError:
        raise
    except PermissionError as exc:
        raise CaptureError("PERMISSION_DENIED") from exc
    except (ImportError, RuntimeError) as exc:
        raise CaptureError("BACKEND_UNAVAILABLE") from exc
    except (OSError, ScreenShotError, ValueError) as exc:
        raise CaptureError("CAPTURE_FAILED") from exc


@dataclass(frozen=True)
class _PublishedFrame:
    frame: CapturedFrame
    area: LogicalBounds
    layout: tuple[Display, ...]
    session: str | None


@dataclass
class _CaptureRun:
    """Bind one capture or measurement series to its first authorized lease."""

    session: str | None = None


class ScreenCapture:
    """Capture one display or region. Construct with a fake or an explicit MSSBackend.

    A new attempt retires the previous frame, including when capture fails.
    The service retains only its latest image. For native reads and delivery,
    the injected owner must confirm the current session and exact region.
    """

    def __init__(
        self,
        backend: CaptureBackend,
        *,
        clock_ns: Callable[[], int] = perf_counter_ns,
        wall_clock: Callable[[], float] = time,
    ) -> None:
        self._backend = backend
        self._clock_ns = clock_ns
        self._wall_clock = wall_clock
        self._lock = RLock()
        self._native = backend if isinstance(backend, MSSBackend) else None
        self._published: _PublishedFrame | None = None

    def _inventory(
        self, session: str | None = None
    ) -> tuple[tuple[Display, ...], str | None]:
        if self._native is None:
            displays = self._backend.displays()
            if any(isinstance(display, _MSSDisplay) for display in displays):
                raise CaptureError("NATIVE_BACKEND_REQUIRED")
        else:
            if session is None:
                session = self._native._epoch(None)
            displays = self._native.displays(expected_session=session)
        layout = tuple(sorted(displays, key=lambda d: d.display_id))
        if (
            len({d.display_id for d in layout}) != len(layout)
            or sum(d.is_primary for d in layout) != 1
        ):
            raise CaptureError("DISPLAY_CHANGED")
        return layout, session

    def displays(self) -> tuple[Display, ...]:
        """Refresh the display inventory and retire any invalidated frame."""
        with self._lock, _backend_errors():
            previous, self._published = self._published, None
            layout, session = self._inventory()
            if previous and previous.layout == layout and previous.session == session:
                self._published = previous
            return layout

    def _current_frame(self) -> CapturedFrame:
        with self._lock, _backend_errors():
            previous, self._published = self._published, None
            if previous is None:
                raise CaptureError("STALE_FRAME")
            layout, _ = self._inventory(previous.session)
            if layout != previous.layout:
                raise CaptureError("DISPLAY_CHANGED")
            if self._native is not None:
                self._native.check_access(
                    previous.area, expected_session=previous.session
                )
            self._published = previous
            return previous.frame

    def current_observation(self) -> Observation:
        """Return the latest observation after rechecking its layout and lease."""
        return self._current_frame().observation

    def resolve(self, image_ref: str) -> bytes:
        """Resolve the current observation's opaque handle to encoded model pixels."""
        with self._lock:
            frame = self._current_frame()
            if frame.observation.image_ref != image_ref:
                raise CaptureError("STALE_FRAME")
            return frame.encoded

    def observe(self) -> Observation:
        """Implement Perception.observe for one full primary-display frame."""
        return self.capture().observation

    def capture(self, **options: Unpack[CaptureOptions]) -> CapturedFrame:
        """Capture one global logical region and encode its transformed image.

        Supply a raw-pixel transform or an aspect-preserving maximum model side.
        CaptureError.timing includes the failed stage and all attempted durations.
        """
        return self._capture(_CaptureRun(), **options)

    def _capture(
        self,
        run: _CaptureRun,
        *,
        display_id: str | None = None,
        region: LogicalBounds | None = None,
        transform: CaptureTransform | None = None,
        max_side: int | None = None,
        image_format: Literal["PNG", "JPEG"] = "PNG",
    ) -> CapturedFrame:
        stage: CaptureStage = "capture"
        durations: dict[str, float] = {}
        with self._lock:
            self._published = None
            try:
                with _stage(self._clock_ns, durations, stage), _backend_errors():
                    if max_side is not None and (
                        type(max_side) is not int
                        or max_side < 1
                        or transform is not None
                    ):
                        raise CaptureError("INVALID_TRANSFORM")
                    if image_format not in ("PNG", "JPEG"):
                        raise CaptureError("INVALID_FORMAT")
                    if self._native is not None and run.session is None:
                        # Keep the grant even when the first OS probe fails.
                        run.session = self._native._epoch(None)
                    layout, _ = self._inventory(run.session)
                    display, area = _select_area(layout, display_id, region)
                    captured_at = self._wall_clock()
                    if self._native is None:
                        shot = self._backend.grab(area)
                        if isinstance(shot, _MSSPixels):
                            raise CaptureError("NATIVE_BACKEND_REQUIRED")
                    else:
                        shot = self._native.grab(area, expected_session=run.session)
                    if (
                        shot.width <= 0
                        or shot.height <= 0
                        or len(shot.raw) != shot.width * shot.height * 4
                    ):
                        raise CaptureError("CAPTURE_FAILED")
                    after, _ = self._inventory(run.session)
                    if after != layout:
                        raise CaptureError("DISPLAY_CHANGED")
                stage = "resize"
                with _stage(self._clock_ns, durations, stage):
                    image, transform = _model_image(shot, transform, max_side)
                stage = "delivery"
                try:
                    frame_id = uuid4().hex
                    observation = Observation(
                        frame_id=frame_id,
                        image_ref=f"image-{frame_id}",
                        display_id=display.display_id,
                        pixel_width=shot.width,
                        pixel_height=shot.height,
                        logical_width=area.width,
                        logical_height=area.height,
                        origin_x=area.x,
                        origin_y=area.y,
                        captured_at=captured_at,
                        capture_ms=durations["capture"],
                        capture_transform=transform,
                    )
                except ValidationError as exc:
                    raise CaptureError("INVALID_FRAME_METADATA") from exc
                stage = "encode"
                with _stage(self._clock_ns, durations, stage):
                    encoded, url = _encode(image, image_format)
                stage = "delivery"
                if self._native is not None:
                    with _backend_errors():
                        self._native.check_access(area, expected_session=run.session)
            except CaptureError as exc:
                exc.timing = FrameTiming(
                    durations["capture"],
                    durations.get("resize"),
                    durations.get("encode"),
                    exc.code,
                    failed_stage=stage,
                )
                raise

            timing = FrameTiming(
                durations["capture"], durations["resize"], durations["encode"], None
            )
            frame = CapturedFrame(observation, encoded, timing, url)
            self._published = _PublishedFrame(frame, area, layout, run.session)
            return frame

    def measure(
        self, count: int = 100, **options: Unpack[CaptureOptions]
    ) -> CaptureReport:
        """Measure up to count attempts. A revoked native lease ends the series."""
        if type(count) is not int or count < 1:
            raise ValueError("count must be a positive integer")
        samples: list[FrameTiming] = []
        run = _CaptureRun()
        for _ in range(count):
            try:
                samples.append(self._capture(run, **options).timing)
            except CaptureError as exc:
                assert exc.timing is not None
                samples.append(exc.timing)
                if self._native is not None and exc.code in {
                    "SESSION_REQUIRED",
                    "SESSION_CHANGED",
                    "SESSION_UNKNOWN",
                    "PERMISSION_DENIED",
                    "PERMISSION_UNKNOWN",
                }:
                    break
        return summarize(samples)
