"""Task-local fake peripherals. No live backend or evaluator is registered here."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from time import perf_counter, time
from typing import Literal
from uuid import uuid4

from benchmarks.tasks.v1.catalog import (
    CONTACT,
    CONTROL,
    FILE,
    MESSAGE,
    QUERY,
    TARGET,
    TASKS,
    URL,
    Scenario,
)
from benchmarks.tasks.v1.evidence import (
    INDEX,
    CapturedFrame,
    Chat,
    Page,
    Search,
    Windows,
)
from benchmarks.tasks.v1.surface import HEIGHT, WIDTH, Surface, document_lines, strip
from benchmarks.tasks.v1.visual import ScreenChecks, VisualReplay
from deskagent.agent.core import ReactLoop
from deskagent.agent.state import advance
from deskagent.safety.validator import ActionValidator
from deskagent.schemas import Action, ActionResult, Observation, TaskState
from deskagent.schemas.action import ClickAction, TypeAction
from deskagent.schemas.observation import LogicalBounds

_CONTROLS = {
    "T01": ("Chrome", "Address", "Go"),
    "T02": ("Query", "Search", *(link.url for link in INDEX)),
    "T03": (FILE,),
    "T04": (CONTACT, "Message"),
    "T05": ("Close", "Confirm close"),
}


class Replay:
    """Own a single trial. Discard this instance on reset, including its loop."""

    def __init__(self, spec: Scenario) -> None:
        self.spec = spec
        self.surface = Surface.fresh(spec)
        self.current: Observation | None = None
        self.last_frame: CapturedFrame | None = None
        self._started = False
        self._cancelled: Callable[[], bool] = lambda: False
        self._paused: Callable[[], bool] = lambda: False
        self.images: dict[str, bytes] = {}
        self.stopped: Callable[[], bool] = lambda: True
        # A manually authored single-frame response, separate from the file bytes.
        # Neither the independent checker nor its evidence is a model dependency.
        replies: dict[tuple[bytes, ...], str] = {}
        if spec.task_id == "T03":
            reply = "山水\nDesk 007"
            replies[(strip("sample.txt"), *document_lines(reply))] = reply
        self.model = VisualReplay(self.images.__getitem__, replies.get)
        self.inputs = 0
        self.loop = ReactLoop(
            perception=self,
            model=self.model,
            validator=ActionValidator(),
            policy=self,
            executor=self,
            verifier=ScreenChecks(self.images.__getitem__),
            advance=advance,
            session=self.session,
            current=lambda: self.current,
            attempt_history=lambda: (),
            execution_enabled=True,
            timeout_s=spec.timeout_s,
        )

    def ready(self) -> bool:
        """Check the fixed batch starting point without mutating a resumed loop."""
        return (
            self.spec == TASKS.get(self.spec.task_id)
            and not self._started
            and self.loop.execution_enabled is True
            and self.loop.timeout_s == self.spec.timeout_s
            and self.surface == Surface.fresh(self.spec)
            and self.current is None
            and self.last_frame is None
            and not self.images
            and not self.inputs
            and not self.model.predictions
        )

    @contextmanager
    def session(self, stopped: Callable[[], bool]) -> Iterator[None]:
        """Limit access to the current turn and release even on adapter failures."""
        self.stopped = stopped
        try:
            yield
        finally:
            self.stopped = lambda: True
            self.current = None
            self.images.clear()

    def observe(self) -> Observation:
        """Capture a new immutable image, with a unique handle on every call."""
        started = perf_counter()
        frame_id = uuid4().hex
        facts = self.surface.facts
        self.images[frame_id] = self.surface.raster()
        if self.surface.facts is not facts:
            raise ValueError("capture_changed")
        self.current = Observation(
            frame_id=frame_id,
            image_ref=frame_id,
            display_id="synthetic",
            pixel_width=WIDTH,
            pixel_height=HEIGHT,
            logical_width=WIDTH,
            logical_height=HEIGHT,
            origin_x=0,
            origin_y=0,
            active_app="V1Fixture",
            window_id=self.surface.window,
            window_bounds=LogicalBounds(x=0, y=0, width=WIDTH, height=HEIGHT),
            captured_at=time(),
            capture_ms=(perf_counter() - started) * 1000,
        )
        self.last_frame = CapturedFrame(frame_id, facts, self.spec)
        return self.current

    def _authorized(self, frame: Observation) -> bool:
        facts = self.surface.facts
        if self.spec.task_id == "T01" and not (
            isinstance(facts, Page)
            and facts.browser in ("", "Chrome")
            and not facts.url
            and facts.load == "pending"
            and (not self.surface.value or self.surface.value == URL)
        ):
            return False
        if self.spec.task_id == "T02" and not (
            isinstance(facts, Search)
            and facts.selected_url is None
            and facts.page is None
            and (
                facts == Search("", "pending", (), None, None)
                or facts == Search(QUERY, "ready", INDEX, None, None)
            )
            and self.surface.value in ("", QUERY)
        ):
            return False
        if self.spec.task_id == "T05" and not (
            isinstance(facts, Windows)
            and facts.app == "TestPad"
            and facts.running
            and facts.opened == (TARGET, CONTROL)
            and not facts.minimized
        ):
            return False
        if self.spec.task_id == "T04" and not (
            isinstance(facts, Chat)
            and facts.app == "TestChat"
            and facts.contact in ("", CONTACT)
            and not facts.saved
            and facts.draft is None
            and not facts.sent
            and not facts.simulated_delivery
            and not facts.real_delivery
        ):
            return False
        return (
            not self.stopped()
            and frame is self.current
            and self.last_frame is not None
            and self.last_frame.facts is facts
            and 0 <= time() - frame.captured_at <= self.loop.max_frame_age_s
            and frame.window_id == self.surface.window
            and frame.window_id == (TARGET if self.spec.task_id == "T05" else "shell")
            and self.images.get(frame.image_ref) == self.surface.raster()
        )

    def allow_model_request(self, task: TaskState, observation: Observation) -> bool:
        """Only the assigned synthetic task and current frame may be used."""
        return (
            task.task_id == self.spec.task_id
            and task.instruction == self.spec.instruction
            and self._authorized(observation)
        )

    def _resolve_input(self, action: Action, frame: Observation) -> str | None:
        """Resolve once per authorization check so only the checked hit can fire."""
        request = action.root
        if not self._authorized(frame) or request.frame_id != frame.frame_id:
            return None
        if isinstance(request, ClickAction):
            (point,) = ActionValidator().points(action, frame)
            control = self.surface.hit(*point)
            return control if control in _CONTROLS[self.spec.task_id] else None
        if isinstance(request, TypeAction):
            permitted = {"T01": URL, "T02": QUERY, "T04": MESSAGE}
            facts = self.surface.facts
            if (
                self.surface.focused
                and request.parameters.text == permitted.get(self.spec.task_id)
                and (not isinstance(facts, Chat) or facts.contact == CONTACT)
            ):
                return request.parameters.text
        return None

    def review(
        self,
        task: TaskState,
        action: Action,
        observation: Observation,
    ) -> Literal["ALLOW", "DENY"]:
        """Refuse any control outside the active fixture."""
        if (
            self.allow_model_request(task, observation)
            and self._resolve_input(action, observation) is not None
        ):
            return "ALLOW"
        return "DENY"

    def execute(
        self, action: Action, observation: Observation, *, dry_run: bool = True
    ) -> ActionResult:
        """Recheck current context immediately before dispatching the in-memory event."""
        start = perf_counter()
        request = action.root
        value = self._resolve_input(action, observation)
        # Hit testing and rasterization can be interrupted. Poll after both.
        error = None
        if (
            value is None
            or self.current is not observation
            or self.last_frame is None
            or self.last_frame.facts is not self.surface.facts
            or not 0 <= time() - observation.captured_at <= self.loop.max_frame_age_s
        ):
            error = "context_changed"
        if self.stopped():
            if self._cancelled():
                error = "cancelled"
            else:
                error = "interrupted" if self._paused() else "timeout"
        allowed = error is None
        if allowed and not dry_run and value is not None:
            if isinstance(request, TypeAction):
                self.surface.type_text(value)
            else:
                self.surface.click(value)
            self.inputs += 1
        return ActionResult(
            action_id=request.action_id,
            frame_id=request.frame_id,
            status=("DRY_RUN" if dry_run else "EXECUTED") if allowed else "BLOCKED",
            error=error,
            execute_ms=(perf_counter() - start) * 1000,
        )

    def run(
        self,
        task: TaskState | None = None,
        *,
        dry_run: bool = False,
        cancelled: Callable[[], bool] = lambda: False,
        pause_requested: Callable[[], bool] = lambda: False,
    ) -> TaskState:
        """Run the production loop with only local, simulated input enabled."""
        self._started = True
        self._cancelled, self._paused = cancelled, pause_requested
        try:
            state = self.loop.run_task(
                task or self.spec.new_task(),
                dry_run=dry_run,
                cancelled=cancelled,
                pause_requested=pause_requested,
                on_state=lambda state: None,
            )
            if self.last_frame:
                self.last_frame = replace(
                    self.last_frame, at_exit=self.surface.facts, terminal=state
                )
            return state
        finally:
            self._cancelled = self._paused = lambda: False

    def close(self) -> None:
        """Clear mutable app data after inspection. A new trial needs a new host."""
        self.images.clear()
        self.current = None
        self.last_frame = None
        self.model.read_reply = lambda pixels: None
        self.surface = Surface.fresh(self.spec)
        self.loop.execution_enabled = False
