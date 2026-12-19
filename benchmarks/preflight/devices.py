"""In-memory input endpoints and an observable, synthetic window list."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import NoReturn

from benchmarks.tasks.v1.catalog import CONTROL
from deskagent.control.mouse import InputPreflightError
from benchmarks.tasks.v1.evidence import Windows
from benchmarks.tasks.v1.surface import Surface, strip


class ListedSurface(Surface):
    """Show the complete open-window list on the designated control window."""

    def raster(self) -> bytes:
        """Encode the remaining windows as a visible row in the new frame."""
        rgb = super().raster()
        facts = self.facts
        if isinstance(facts, Windows) and facts.foreground == CONTROL:
            row = strip("Open: " + ", ".join(facts.opened))
            return rgb[: len(row)] + row + rgb[2 * len(row) :]
        return rgb


def _forbidden(*args: object) -> NoReturn:
    raise PermissionError("event_outside_fixture")


@dataclass
class MemoryInput:
    """Apply a click or buffer individual characters until the approved literal ends."""

    surface: Surface
    literal: str | None
    admitted: Callable[[str], bool]
    partial: str = ""
    completed: int = 0

    def click(self, x: int, y: int, button: str, count: int) -> None:
        """Dispatch exactly one hit-tested left click on the private surface."""
        hit = self.surface.hit(x, y)
        if button != "left" or count != 1 or not hit or not self.admitted(hit):
            raise InputPreflightError("invalid_click")
        self.surface.click(hit)
        self.completed += 1

    def write_char(self, char: str) -> None:
        """Partial delivery stays visible to tests, never auto-completes a draft."""
        if (
            not self.literal
            or len(char) != 1
            or not self.literal.startswith(self.partial + char)
            or not self.admitted(self.literal)
        ):
            raise InputPreflightError("invalid_character")
        self.partial += char
        if self.partial == self.literal:
            self.surface.type_text(self.partial)
            self.completed += 1
            self.partial = ""

    move = down = drag_to = up = scroll = key_down = key_up = temporary_text = (
        _forbidden
    )
