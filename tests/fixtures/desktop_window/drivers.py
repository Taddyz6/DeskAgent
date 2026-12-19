"""In-memory devices for the dedicated window. Coordinates are desktop points."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from threading import Event

from deskagent.control.mouse import InputPreflightError

from .surface import Surface


class FakeClock:
    """Advance virtual seconds only when the test or the executor requests it."""

    def __init__(self) -> None:
        self._seconds = 0.0

    def advance(self, seconds: float) -> None:
        """Elapse a nonnegative interval without sleeping."""
        if seconds < 0:
            raise ValueError("negative time interval")
        self._seconds += seconds

    def monotonic(self) -> float:
        """Read elapsed virtual seconds."""
        return self._seconds

    def wall_time(self) -> float:
        """Supply the same Unix time base to the session, capture and executor."""
        return 1_700_000_000.0 + self._seconds

    def wait(self, cancelled: Event, seconds: float) -> bool:
        """Honor an already signalled stop before advancing virtual time."""
        if not cancelled.is_set():
            self.advance(seconds)
        return cancelled.is_set()


class MemoryClipboard:
    """Temporarily own a synthetic text slot during a Unicode paste."""

    def __init__(self) -> None:
        self._text: str | None = None
        self._revision = 0
        self.writes = 0

    @property
    def text(self) -> str | None:
        """Read the fixture's private text slot."""
        return self._text

    @text.setter
    def text(self, value: str | None) -> None:
        self._revision += 1
        self._text = value

    @contextmanager
    def temporary_text(self, text: str) -> Iterator[Callable[[], None]]:
        """Restore the previous text if the fixture still owns this write."""
        previous = self.text
        self.text = text
        self.writes += 1
        revision = self._revision

        def check_owner() -> None:
            if self._revision != revision:
                raise RuntimeError("fixture clipboard changed")

        try:
            yield check_owner
        finally:
            if self._revision == revision:
                self.text = previous


class WindowInput:
    """Deliver clicks, scrolling and text to one Surface in window-local units."""

    def __init__(
        self, surface: Surface, origin: tuple[int, int], clipboard: MemoryClipboard
    ) -> None:
        self.surface = surface
        self._origin = origin
        self.clipboard = clipboard
        self.pointer = origin
        self.event_count = 0
        self._held: set[str] = set()
        self._drag_start: tuple[int, int] | None = None

    def _local(self, x: int, y: int) -> tuple[int, int]:
        return x - self._origin[0], y - self._origin[1]

    def move(self, x: int, y: int) -> None:
        """Move the synthetic pointer."""
        self.pointer = (x, y)
        self.event_count += 1

    def click(self, x: int, y: int, button: str, count: int) -> None:
        """Hit-test each click in a single, double or secondary click."""
        if button == "left":
            self.surface.click(*self._local(x, y))
        elif button == "right":
            self.surface.right_click(*self._local(x, y))
        else:
            raise InputPreflightError("unsupported fixture button")
        self.pointer = (x, y)
        self.event_count += 1

    def scroll(self, dx: int, dy: int, x: int, y: int) -> None:
        """Scroll by signed line units within the fixture's vertical viewport."""
        if dx:
            raise InputPreflightError("unsupported horizontal scroll")
        self.event_count += 1
        self.surface.scroll(*self._local(x, y), dy)

    def write_char(self, char: str) -> None:
        """Deliver literal typed text to the focused input."""
        self.event_count += 1
        self.surface.insert(char)

    def key_down(self, key: str) -> None:
        """Recognize select-all and paste chords in the dedicated text input."""
        if key == "a" and "command" in self._held:
            self.surface.select_all()
        elif key == "v" and "command" in self._held:
            self.surface.insert(self.clipboard.text or "")
        elif key == "backspace" and not self._held:
            self.surface.backspace()
        elif key != "command":
            raise InputPreflightError("unsupported fixture chord")
        self._held.add(key)
        self.event_count += 1

    def key_up(self, key: str) -> None:
        """Release one held synthetic key, including interrupted chord cleanup."""
        self._held.discard(key)
        self.event_count += 1

    def down(self, x: int, y: int) -> None:
        """Remember the approved drag origin."""
        self._drag_start = self._local(x, y)
        self.move(x, y)

    def drag_to(self, x: int, y: int) -> None:
        """Move the held pointer to the approved destination."""
        self.move(x, y)

    def up(self, x: int, y: int) -> None:
        """Release the pointer and let the surface decide whether a drop occurred."""
        self.move(x, y)
        if self._drag_start is not None:
            self.surface.drag(*self._drag_start, *self._local(x, y))
            self._drag_start = None
