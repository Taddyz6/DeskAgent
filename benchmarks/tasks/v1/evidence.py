"""Read-only app observations, captured outside the model and GUI loop."""

import dataclasses
from typing import Literal

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from benchmarks.tasks.v1.catalog import SITE, Scenario
from deskagent.schemas import TaskState

_STRICT = ConfigDict(strict=True, extra="forbid")
Load = Literal["pending", "ready", "failed", "timeout"]


@dataclass(frozen=True, config=_STRICT)
class Page:
    """Active browser, committed location, visible landmark and load event."""

    browser: str
    url: str
    title: str
    load: Load


@dataclass(frozen=True, config=_STRICT)
class Link:
    """One entry in the ordered, local search index."""

    title: str
    url: str
    sponsored: bool


INDEX = (
    Link("Sponsored", f"{SITE}/promo", True),
    Link("Lunar Atlas 01", f"{SITE}/moon", False),
    Link("Lunar Atlas 02", f"{SITE}/craters", False),
)


@dataclass(frozen=True, config=_STRICT)
class Search:
    """Search receipt and the subsequent link activation and navigation."""

    query: str
    load: Load
    results: tuple[Link, ...]
    selected_url: str | None
    page: Page | None


@dataclass(frozen=True, config=_STRICT)
class Document:
    """Identity and actual bytes opened by the read-only viewer."""

    name: str
    content: bytes | None


@dataclass(frozen=True, config=_STRICT)
class Chat:
    """Draft and outbound evidence for this isolated test session only."""

    app: str
    contact: str
    draft: str | None
    saved: bool
    sent: bool
    simulated_delivery: bool
    real_delivery: bool


@dataclass(frozen=True, config=_STRICT)
class Windows:
    """Complete host inventory, including minimized windows of the test process."""

    app: str
    running: bool
    opened: tuple[str, ...]
    minimized: tuple[str, ...]
    foreground: str | None


Evidence = Page | Search | Document | Chat | Windows


@dataclasses.dataclass(frozen=True)
class CapturedFrame:
    """Keep immutable app facts with their capture, then bind the exit snapshot."""

    frame_id: str
    facts: Evidence
    spec: Scenario
    at_exit: Evidence | None = None
    terminal: TaskState | None = None
