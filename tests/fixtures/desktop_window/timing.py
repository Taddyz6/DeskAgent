"""Run the dedicated window pixels through a deterministic 100-attempt replay."""

from unittest.mock import patch

from mss import ScreenShot
from PIL import Image

from deskagent.perception.screenshot import CaptureReport, Display, ScreenCapture
from deskagent.schemas.observation import LogicalBounds

from .surface import HEIGHT, WIDTH, Surface


# The first four attempts fail in capture, resize, encode and delivery order.
_CAPTURE_MS = (150, 50, 90, 60) + (20,) * 50 + (50,) * 38 + (60,) * 8


class _WindowReplay:
    """Replay one fixed fixture region and advance an in-memory clock at grab."""

    def __init__(self) -> None:
        self.region = LogicalBounds(x=0, y=0, width=WIDTH, height=HEIGHT)
        self.pixels = Surface().render().tobytes("raw", "BGRX")
        self.attempt = 0
        self.now_ns = 0

    def displays(self) -> tuple[Display, ...]:
        """Expose only the synthetic window in this inventory."""
        return (Display("window", self.region, True),)

    def timestamp(self) -> float:
        """Begin an attempt with a Unix timestamp, invalid on the fourth frame."""
        self.attempt += 1
        return -1.0 if self.attempt == 4 else 1_000.0 + self.now_ns / 1_000_000_000

    def grab(self, region: LogicalBounds) -> ScreenShot:
        """Return only the synthetic window pixels, with one scripted read failure."""
        if region != self.region:
            raise ValueError("unexpected replay region")
        self.now_ns += _CAPTURE_MS[self.attempt - 1] * 1_000_000
        if self.attempt == 1:
            raise OSError("synthetic read failure")
        return ScreenShot.from_size(bytearray(self.pixels), WIDTH, HEIGHT)


def measure_window() -> CaptureReport:
    """Measure 100 scripted attempts, using synthetic milliseconds at each stage.

    Pillow performs the resize and PNG encoding on every successful path. Its
    entry points advance the fake clock even when a scripted failure interrupts
    the operation. The capture service classifies failures and summarizes times.
    """
    replay = _WindowReplay()
    capture = ScreenCapture(
        replay, clock_ns=lambda: replay.now_ns, wall_clock=replay.timestamp
    )
    resize = Image.Image.resize
    save = Image.Image.save

    def timed_resize(image: Image.Image, *args, **kwargs) -> Image.Image:
        replay.now_ns += 7_000_000
        if replay.attempt == 2:
            raise OSError("synthetic resize failure")
        return resize(image, *args, **kwargs)

    def timed_save(image: Image.Image, *args, **kwargs) -> None:
        replay.now_ns += 11_000_000
        if replay.attempt == 3:
            raise OSError("synthetic encoding failure")
        save(image, *args, **kwargs)

    with (
        patch.object(Image.Image, "resize", timed_resize),
        patch.object(Image.Image, "save", timed_save),
    ):
        return capture.measure(count=100, region=replay.region, max_side=160)
