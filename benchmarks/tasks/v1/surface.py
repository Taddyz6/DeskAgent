"""An in-memory test surface. Only RGB pixels pass through the image resolver."""

from dataclasses import dataclass, replace

from PIL import Image, ImageDraw

from benchmarks.tasks.v1.catalog import (
    CONTACT,
    CONTROL,
    FILE,
    QUERY,
    SITE,
    TARGET,
    TEXT,
    URL,
    Scenario,
)
from benchmarks.tasks.v1.evidence import (
    INDEX,
    Chat,
    Document,
    Evidence,
    Page,
    Search,
    Windows,
)

WIDTH, ROW, ROWS = 320, 24, 7
HEIGHT = ROW * ROWS
BUTTON = "#2058aa"
LINK = "#3247a0"
AD = "#946018"
FOCUSED = "#006944"
LABEL = "#28303b"


def strip(label: str, color: str = LABEL) -> bytes:
    """Render one visible row of the fixture using only bundled fonts."""
    image = Image.new("RGB", (WIDTH, ROW), color)
    pen = ImageDraw.Draw(image)
    if label == "山水":
        # The bundled Latin font lacks these two glyphs. Draw their strokes.
        for stroke in (
            (10, 8, 10, 19, 24, 19, 24, 8),
            (17, 4, 17, 19),
            (30, 9, 35, 9, 33, 15, 29, 19),
            (38, 4, 38, 20, 35, 19),
            (39, 9, 45, 5),
            (39, 9, 42, 15, 47, 19),
        ):
            pen.line(stroke, fill="white", width=2)
    else:
        pen.text((10, 5), label, fill="white")
    return image.tobytes()


def rows(rgb: bytes) -> tuple[bytes, ...]:
    """Partition a full screenshot on the fixture's fixed row grid."""
    size = WIDTH * ROW * 3
    if len(rgb) != size * ROWS:
        raise ValueError("invalid_raster")
    return tuple(rgb[i : i + size] for i in range(0, len(rgb), size))


def document_lines(text: str) -> tuple[bytes, ...]:
    """Project a two-line candidate onto the viewer, rejecting unsupported glyphs."""
    lines = text.split("\n")
    if (
        len(lines) != 2
        or lines[0] != "山水"
        or not lines[1].isascii()
        or not lines[1].isprintable()
        or len(lines[1]) > 30
    ):
        return ()
    return strip(lines[0]), strip(lines[1] + "|")


@dataclass
class Surface:
    """Simulate app state transitions from hit-tested events, never a step index."""

    facts: Evidence
    focused: bool = False
    value: str = ""
    confirm: bool = False

    @classmethod
    def fresh(cls, spec: Scenario) -> "Surface":
        """Allocate a new virtual application with no persistent profile."""
        initial: dict[str, Evidence] = {
            "T01": Page("", "", "", "pending"),
            "T02": Search("", "pending", (), None, None),
            "T03": Document("", None),
            "T04": Chat("TestChat", "", None, False, False, False, False),
            "T05": Windows("TestPad", True, (TARGET, CONTROL), (), TARGET),
        }
        return cls(initial[spec.task_id])

    @property
    def window(self) -> str | None:
        """Chrome opens within a stable simulated shell. Pad uses distinct windows."""
        return self.facts.foreground if isinstance(self.facts, Windows) else "shell"

    def _input(self, field: str, submit: str) -> list[tuple[str, bytes]]:
        if self.value:
            return [("", strip(self.value)), (submit, strip(submit, BUTTON))]
        if self.focused:
            return [("", strip(field + " |", FOCUSED))]
        return [(field, strip(field, BUTTON))]

    def _layout(self) -> list[tuple[str, bytes]]:
        facts = self.facts
        if isinstance(facts, Page):
            if not facts.browser:
                return [("Chrome", strip("Chrome", BUTTON))]
            if not facts.url:
                return [("", strip("Chrome"))] + self._input("Address", "Go")
            return _browser(facts)
        if isinstance(facts, Search):
            if facts.page:
                return _browser(facts.page)
            if facts.load == "pending":
                return [("", strip(f"{SITE}/search"))] + self._input("Query", "Search")
            return [("", strip(facts.query))] + [
                (item.url, strip(item.title, AD if item.sponsored else LINK))
                for item in facts.results
            ]
        if isinstance(facts, Document):
            if facts.content is None:
                return [(FILE, strip(FILE, BUTTON))]
            return [("", strip(facts.name))] + [
                ("", line) for line in document_lines(facts.content.decode("utf-8"))
            ]
        if isinstance(facts, Chat):
            if not facts.contact:
                return [(name, strip(name, BUTTON)) for name in ("Echo-05", CONTACT)]
            header = [("", strip(facts.contact))]
            if facts.saved:
                return header + [("", strip("Draft")), ("", strip(facts.draft or ""))]
            return header + self._input("Message", "Save")
        if facts.foreground != TARGET:
            return [("", strip(CONTROL))]
        button = "Confirm close" if self.confirm else "Close"
        return [("", strip(TARGET)), (button, strip(button, BUTTON))]

    def raster(self) -> bytes:
        """Take an immutable RGB snapshot without embedding control metadata."""
        content = b"".join(pixels for _, pixels in self._layout())
        return content.ljust(WIDTH * HEIGHT * 3, b"\x00")

    def hit(self, x: int, y: int) -> str:
        """Resolve the event using the current layout, including noninteractive rows."""
        layout = self._layout()
        if 0 <= x < WIDTH and 0 <= y < len(layout) * ROW:
            return layout[y // ROW][0]
        return ""

    def type_text(self, text: str) -> None:
        """Write only into the focused synthetic field, without a clipboard."""
        if not self.focused:
            raise ValueError("no_field")
        self.focused = False
        self.value = text
        if isinstance(self.facts, Chat):
            self.facts = replace(self.facts, draft=text, saved=True)

    def click(self, control: str) -> None:
        """Apply one control activation dispatched by the fake executor."""
        facts = self.facts
        if control in {"Address", "Query", "Message"}:
            self.focused = True
        elif isinstance(facts, Page):
            if control == "Chrome":
                self.facts = Page("Chrome", "", "", "pending")
            elif control == "Go":
                self.facts = (
                    Page(facts.browser, URL, "Atlas 01", "ready")
                    if self.value == URL
                    else Page(facts.browser, self.value, "", "failed")
                )
        elif isinstance(facts, Search):
            if control == "Search":
                self.facts = Search(
                    self.value,
                    "ready",
                    INDEX if self.value == QUERY else (),
                    None,
                    None,
                )
            else:
                for link in facts.results:
                    if control == link.url:
                        page = Page("Chrome", link.url, link.title, "ready")
                        self.facts = replace(facts, selected_url=link.url, page=page)
        elif isinstance(facts, Document) and control == FILE:
            self.facts = Document(FILE, TEXT)
        elif isinstance(facts, Chat):
            self.facts = replace(facts, contact=control)
        elif isinstance(facts, Windows) and facts.foreground == TARGET:
            if control == "Close":
                self.confirm = True
            elif control == "Confirm close" and self.confirm:
                remaining = tuple(w for w in facts.opened if w != TARGET)
                self.facts = replace(
                    facts,
                    opened=remaining,
                    foreground=remaining[0] if remaining else None,
                )


def _browser(page: Page) -> list[tuple[str, bytes]]:
    return [("", strip(value)) for value in (page.url, page.title, page.load)]
