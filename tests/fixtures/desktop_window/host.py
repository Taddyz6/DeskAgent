"""Compose FRAME and CONTROL around an exclusively reserved, in-memory fixture."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from uuid import uuid4

from mss import ScreenShot
from PIL import Image

from deskagent.control.desktop_session import DesktopSession
from deskagent.control.executor import ControlledExecutor
from deskagent.perception.coordinates import FrameCoordinates, StaleFrameError
from deskagent.perception.screenshot import (
    CaptureError,
    Display,
    MSSBackend,
    ScreenCapture,
)
from deskagent.safety.permissions import ControlBlocked, InputPermissions
from deskagent.schemas import Action, Observation
from deskagent.schemas.observation import LogicalBounds

from .drivers import FakeClock, MemoryClipboard, WindowInput
from .surface import HEIGHT, INPUT, WIDTH, Surface

EpochProbe = Callable[[LogicalBounds | None], str | None]
WINDOW_ID = "fixture-window"


def _contains(outer: LogicalBounds, inner: LogicalBounds) -> bool:
    return (
        outer.x <= inner.x
        and outer.y <= inner.y
        and inner.x + inner.width <= outer.x + outer.width
        and inner.y + inner.height <= outer.y + outer.height
    )


class _WindowBackend(MSSBackend):
    """Exercise FRAME's lease checks, substituting every OS-facing operation."""

    def __init__(
        self, epoch: EpochProbe, surface: Surface, window: LogicalBounds, scale: int
    ) -> None:
        super().__init__(current_session=epoch)
        self._permission = epoch
        self._surface = surface
        self._window = window
        self._scale = scale
        screen = LogicalBounds(
            x=window.x - 16, y=window.y - 16, width=WIDTH + 32, height=HEIGHT + 32
        )
        primary = screen.model_copy(update={"x": screen.x + screen.width})
        self._layout = (
            Display("fixture-display", screen, False),
            Display("primary", primary, True),
        )

    def check_access(
        self,
        region: LogicalBounds | None = None,
        *,
        expected_session: str | None = None,
    ) -> str:
        epoch = self._permission(region)
        if epoch is None:
            raise CaptureError("SESSION_REQUIRED")
        if expected_session is not None and epoch != expected_session:
            raise CaptureError("SESSION_CHANGED")
        return epoch

    def displays(self, *, expected_session: str | None = None) -> tuple[Display, ...]:
        self.check_access(expected_session=expected_session)
        return self._layout

    def grab(
        self, region: LogicalBounds, *, expected_session: str | None = None
    ) -> ScreenShot:
        self.check_access(region, expected_session=expected_session)
        x = int(region.x - self._window.x)
        y = int(region.y - self._window.y)
        image = self._surface.render().crop(
            (x, y, x + int(region.width), y + int(region.height))
        )
        if self._scale != 1:
            image = image.resize(
                (image.width * self._scale, image.height * self._scale),
                Image.Resampling.NEAREST,
            )
        pixels = bytearray(image.tobytes("raw", "BGRX"))
        self.check_access(region, expected_session=expected_session)
        return ScreenShot.from_size(pixels, image.width, image.height)


class WindowHost:
    """Keep the fixture devices and grant exclusive access to the focused window."""

    def __init__(
        self,
        lock_path: Path,
        *,
        scale: int = 2,
        origin: tuple[int, int] = (-640, 32),
    ) -> None:
        if not isinstance(lock_path, Path) or not lock_path.is_absolute():
            raise ValueError("an explicit, absolute fixture lock path is required")
        if type(scale) is not int or scale < 1:
            raise ValueError("expected a positive integer backing scale")
        self.bounds = LogicalBounds(
            x=origin[0], y=origin[1], width=WIDTH, height=HEIGHT
        )
        self.clock = FakeClock()
        self.surface = Surface()
        self.clipboard = MemoryClipboard()
        self.input = WindowInput(self.surface, origin, self.clipboard)
        self.accessibility = True
        self._lock_path = lock_path
        self._scale = scale
        self._window_id = WINDOW_ID
        self._focus_lock = Lock()
        self._active_session: DesktopSession | None = None

    def _input_context(self) -> tuple[bool, bool, tuple[int, int]]:
        return self.accessibility, self.surface.focused, self.input.pointer

    def switch_window(self, window_id: str) -> None:
        """Apply an operator's focus event and revoke the session losing focus."""
        with self._focus_lock:
            if window_id != self._window_id:
                if self._active_session is not None:
                    self._active_session.release()
                self._window_id = window_id

    @contextmanager
    def reserve(
        self, region: LogicalBounds | None = None
    ) -> Iterator["WindowReservation"]:
        """Grant one reservation for a window region under its own temporary session."""
        area = self.bounds if region is None else region
        if not _contains(self.bounds, area):
            raise CaptureError("SESSION_REQUIRED")
        with DesktopSession(self._lock_path, wall_time=self.clock.wall_time) as session:
            with self._focus_lock:
                if self._window_id != WINDOW_ID:
                    raise CaptureError("SESSION_REQUIRED")
                reservation = WindowReservation(session, self, area, self._scale)
                self._active_session = session
            try:
                yield reservation
            finally:
                reservation.revoke()
                with self._focus_lock:
                    if self._active_session is session:
                        self._active_session = None


class WindowReservation:
    """Capture, approve and dispatch work only during one acquisition of the lock."""

    def __init__(
        self,
        session: DesktopSession,
        host: WindowHost,
        region: LogicalBounds,
        scale: int,
    ) -> None:
        self._session = session
        self._bounds = host.bounds
        self._region = region
        self._input_context = host._input_context
        self._capture_token = uuid4().hex
        self._source: Observation | None = None
        self._approval: tuple[Action, Observation, bool] | None = None
        clock = host.clock
        self.service = ScreenCapture(
            _WindowBackend(self.capture_epoch, host.surface, self._bounds, scale),
            wall_clock=clock.wall_time,
            clock_ns=lambda: round(clock.monotonic() * 1_000_000_000),
        )
        self.executor = ControlledExecutor(
            session=session,
            permissions=self._probe,
            mouse=host.input,
            keyboard=host.input,
            clipboard=host.clipboard,
            clock=clock,
        )

    @property
    def held(self) -> bool:
        """Check whether this reservation still holds its own session."""
        return self._session.held

    def accepts(self, frame: Observation) -> bool:
        """Check that this exact observation belongs to the held reservation."""
        return self._session.accepts(frame)

    def capture_epoch(self, region: LogicalBounds | None) -> str | None:
        """Authorize enumeration or pixels within this reservation's region."""
        if not self.held or (
            region is not None and not _contains(self._region, region)
        ):
            return None
        return self._capture_token

    def revoke(self) -> None:
        """Wake and retire this reservation's executor and relinquish its session."""
        self.executor.cancel()

    def _window_context(self, raw: Observation) -> Observation:
        return raw.model_copy(
            update={
                "active_app": "DeskAgent Fixture",
                "window_id": WINDOW_ID,
                "window_bounds": self._bounds,
            }
        )

    def observe(self, region: LogicalBounds | None = None) -> Observation:
        """Bind the captured region, timestamp and original frame identity under lock."""
        area = self._region if region is None else region

        def capture() -> Observation:
            self._approval = None
            raw = self.service.capture(
                display_id="fixture-display", region=area, max_side=WIDTH
            ).observation
            return self._window_context(raw)

        self._source = self._session.observe(capture)
        return self._source

    def current(self) -> Observation:
        """Cross-check the capture service's latest frame against the held source."""
        source = self._source
        if source is None or not self._session.accepts(source):
            raise CaptureError("STALE_FRAME")
        current = self._window_context(self.service.current_observation())
        try:
            FrameCoordinates(source).check_current(current)
        except StaleFrameError as error:
            raise CaptureError("STALE_FRAME") from error
        return current

    def resolve(self, image_ref: str) -> bytes:
        """Read an image handle only within its original reservation and frame."""
        if self.current().image_ref != image_ref:
            raise CaptureError("STALE_FRAME")
        return self.service.resolve(image_ref)

    def approve(
        self, action: Action, before: Observation, *, clipboard: bool = False
    ) -> None:
        """Record an independent grant for the complete action on this exact source."""
        if not self.accepts(before) or before.frame_id != action.root.frame_id:
            raise ControlBlocked("approval_mismatch")
        self.current()
        self._approval = (action, before, clipboard)

    def _probe(self, action: Action, before: Observation) -> InputPermissions:
        if not self.accepts(before):
            raise ControlBlocked("permission_denied")
        if self._approval is None:
            raise ControlBlocked("confirmation_required")
        approved, source, clipboard = self._approval
        try:
            current = self.current()
        except CaptureError as error:
            raise ControlBlocked("context_changed") from error
        accessibility, focused, pointer = self._input_context()
        if action.root.action in ("type", "hotkey"):
            left, top, right, bottom = INPUT
            field = LogicalBounds(
                x=self._bounds.x + left,
                y=self._bounds.y + top,
                width=right - left,
                height=bottom - top,
            )
            observed = LogicalBounds(
                x=current.origin_x,
                y=current.origin_y,
                width=current.logical_width,
                height=current.logical_height,
            )
            if not focused or not _contains(observed, field):
                raise ControlBlocked("permission_denied")
        return InputPermissions(
            approved_action=approved,
            source=source,
            current=current,
            authorized=True,
            accessibility=accessibility,
            confirmed=True,
            clipboard=clipboard,
            pointer=pointer,
        )
