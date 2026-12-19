"""Exercise the P3 assembly with memory-only peripherals and a private test lock."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import time
from typing import Literal

from PIL import Image

from benchmarks.preflight.devices import ListedSurface, MemoryInput
from benchmarks.preflight.replies import MODEL, LocalChat
from benchmarks.tasks.v1.catalog import (
    CONTROL,
    CONTACT,
    FILE,
    TEXT,
    MESSAGE,
    QUERY,
    TARGET,
    TASKS,
    URL,
    Scenario,
)
from benchmarks.tasks.v1.evidence import Windows, Document, Chat, Search, Page, INDEX
from benchmarks.tasks.v1.replay import Replay
from benchmarks.tasks.v1.surface import HEIGHT, WIDTH, rows, strip
from deskagent.control.desktop_session import DesktopSession
from deskagent.control.executor import ControlledExecutor
from deskagent.feedback.verifier import VisualVerifier
from deskagent.models.base import UploadGrant
from deskagent.models.budget import RequestBudget
from deskagent.models.doubao import DoubaoGUIModel
from deskagent.models.v1_protocol import V1Protocol
from deskagent.safety.permissions import ControlBlocked, InputPermissions
from deskagent.schemas import Action, ActionResult, Feedback, Observation, TaskState


class Preflight(Replay):
    """One synthetic task with a task-local ledger, executor and fixture identity.

    Use a private temporary lock, never a production lock. Only the first
    observation in each reservation is eligible for a local Chat request.
    """

    def __init__(self, spec: Scenario, lock: Path) -> None:
        if spec != TASKS.get(spec.task_id) or not isinstance(lock, Path):
            raise ValueError("invalid_fixture")
        super().__init__(spec)
        self.surface = ListedSurface.fresh(spec)
        literal = {"T01": URL, "T02": QUERY, "T04": MESSAGE}.get(spec.task_id)
        protocol = V1Protocol(allowed_text=literal, allow_answer=spec.task_id == "T03")
        self.desktop = DesktopSession(lock)
        self._control: str | None = None
        self.driver = MemoryInput(self.surface, literal, self._event_allowed)
        self.controller = ControlledExecutor(
            session=self.desktop,
            permissions=lambda a, o: self.permissions(a, o),
            mouse=self.driver,
            keyboard=self.driver,
            clipboard=self.driver,
            interval_s=0,
            max_steps=spec.max_steps,
        )
        self._generation: int | None = None
        self._source: Observation | None = None
        self._grant: UploadGrant | None = None
        self._png = b""
        self.approved: Action | None = None
        self.closing: tuple[TaskState, Action, Observation] | None = None
        # Synthetic budget units model capacity only. There is no provider bill.
        self.budget = RequestBudget(
            max_attempts=spec.max_steps,
            limit_fen=1,
            input_token_bound=4096,
            output_token_bound=512,
            input_fen_per_million=1,
            output_fen_per_million=1,
        )
        self.chat = LocalChat(
            spec.task_id, spec.instruction, protocol.system_prompt, self._approved_image
        )
        self.loop.model = DoubaoGUIModel(
            model_id=MODEL,
            budget=self.budget,
            current_grant=self.grant,
            resolve_image=self._resolve,
            parse_action=protocol,
            enabled=True,
            timeout_s=5,
            system_prompt=protocol.system_prompt,
            transport=self.chat,
        )
        self.loop.attempt_history = lambda: tuple(a.usage for a in self.budget.history)
        self.loop.current = self.current_frame
        if spec.task_id == "T05":
            self.loop.terminal_verifier = self

    def ready(self) -> bool:
        """Keep this protocol exercise out of the original fixed benchmark."""
        return False

    def run(
        self,
        task: TaskState | None = None,
        *,
        dry_run: bool = False,
        cancelled: Callable[[], bool] = lambda: False,
        pause_requested: Callable[[], bool] = lambda: False,
    ) -> TaskState:
        """Start only with an untouched fixture or resume the loop's own snapshot."""
        if not self._started and (
            self.surface != ListedSurface.fresh(self.spec)
            or self.surface is not self.driver.surface
            or task not in (None, self.spec.new_task())
            or self.budget.history
            or self.images
            or self.current is not None
        ):
            raise ValueError("initial_state_drift")
        return super().run(
            task, dry_run=dry_run, cancelled=cancelled, pause_requested=pause_requested
        )

    def close(self) -> None:
        """Discard the display, pending Chat replies and all input permissions."""
        super().close()
        self.driver.surface = self.surface
        self.chat.replies.clear()
        self._revoke()

    def _revoke(self) -> None:
        self._control = None
        self.approved = None
        self._grant = None
        self._png = b""

    @contextmanager
    def session(self, stopped: Callable[[], bool]) -> Iterator[None]:
        """Pin one generation through verification and revoke before unlock."""
        with self.desktop, super().session(stopped):
            self._generation = self.desktop.generation
            try:
                yield
            finally:
                self._revoke()
                self.closing = None
                self._source = None
                self._generation = None
                self.driver.partial = ""

    def _owned(self) -> bool:
        return (
            self._generation is not None
            and self._generation == self.desktop.generation
            and self.surface is self.driver.surface
        )

    def _in_scope(self) -> bool:
        if not self._owned():
            return False
        facts = self.surface.facts
        # This is a capture allow-list for synthetic data, never a hint for
        # the model or a goal predicate. Reject substitutions before rendering.
        if self.spec.task_id == "T01":
            return (
                isinstance(facts, Page)
                and facts.browser in ("", "Chrome")
                and facts.url in ("", URL)
                and self.surface.value in ("", URL)
            )
        if self.spec.task_id == "T02":
            return (
                isinstance(facts, Search)
                and facts.query in ("", QUERY)
                and self.surface.value in ("", QUERY)
                and facts.results in ((), INDEX)
                and (
                    facts.page is None
                    or (
                        facts.page.browser == "Chrome"
                        and facts.page.url in {link.url for link in INDEX}
                    )
                )
            )
        if self.spec.task_id == "T03":
            return isinstance(facts, Document) and (
                (not facts.name and facts.content is None)
                or (facts.name == FILE and facts.content == TEXT)
            )
        if self.spec.task_id == "T04":
            return (
                isinstance(facts, Chat)
                and facts.app == "TestChat"
                and facts.contact in ("", CONTACT)
                and facts.draft in (None, MESSAGE)
                and not (facts.sent or facts.real_delivery or facts.simulated_delivery)
                and self.surface.value in ("", MESSAGE)
            )
        return (
            isinstance(facts, Windows)
            and facts.app == "TestPad"
            and facts.running
            and not facts.minimized
            and facts.opened in ((TARGET, CONTROL), (CONTROL,))
            and facts.foreground in facts.opened
            and (
                facts.foreground == TARGET
                or (
                    self.closing is not None
                    and facts.foreground == CONTROL
                    and CONTROL in facts.opened
                )
            )
        )

    def current_frame(self) -> Observation | None:
        """Probe without recapturing or giving a follow-up frame new input rights."""
        frame = self.current
        if (
            not frame
            or not self.desktop.accepts(frame)
            or not self._in_scope()
            or frame.window_id != self.surface.window
            or self.last_frame is None
            or self.last_frame.facts is not self.surface.facts
        ):
            return None
        return frame

    def observe(self) -> Observation:
        """Validate capture scope first. Post-action images stay read-only."""
        self._revoke()

        def capture() -> Observation:
            if not self._in_scope() or self.stopped():
                raise PermissionError("capture_denied")
            return super(Preflight, self).observe()

        frame = self.desktop.observe(capture)
        if self._source is None:
            self._source = frame
        return frame

    def allow_model_request(self, task: TaskState, observation: Observation) -> bool:
        """Bind only the permitted synthetic task and a pixel-only PNG to the grant."""
        if (
            self._source is not observation
            or self.current_frame() is not observation
            or task.success_condition != self.spec.goal
            or not super().allow_model_request(task, observation)
            or observation.window_bounds is None
        ):
            return False
        out = BytesIO()
        Image.frombytes(
            "RGB", (WIDTH, HEIGHT), self.images[observation.image_ref]
        ).save(out, format="PNG")
        self._png = out.getvalue()
        self._grant = UploadGrant(
            observation=observation,
            region=observation.window_bounds,
            instruction=self.spec.instruction,
            png_sha256=sha256(self._png).hexdigest(),
            redacted=True,
        )
        return self.grant() is not None

    def _same_pixels(self, frame: Observation) -> bool:
        # Focus and text may change without replacing the app facts object.
        # Rendering is local, not a second observation or a new upload grant.
        return (
            self.current_frame() is frame
            and self.images.get(frame.image_ref) == self.surface.raster()
            and self.current_frame() is frame
        )

    def _event_allowed(self, control: str) -> bool:
        frame = self._source
        return (
            frame is not None
            and self.desktop.guarded
            and self.approved is not None
            and control == self._control
            and self._same_pixels(frame)
            and 0 <= time() - frame.captured_at <= self.loop.max_frame_age_s
            and not self.stopped()
            and self.current_frame() is frame
        )

    def grant(self) -> UploadGrant | None:
        """Recheck ownership, age and stops before each local transport attempt."""
        grant = self._grant
        if (
            not grant
            or self.current_frame() is not grant.observation
            or self._source is not grant.observation
            or not self._same_pixels(grant.observation)
            or not 0
            <= time() - grant.observation.captured_at
            <= self.loop.max_frame_age_s
            or self.stopped()
        ):
            return None
        return grant

    def _approved_image(self) -> bytes:
        if self.grant() is None:
            raise PermissionError("expired_grant")
        return self._png

    def _resolve(self, ref: str) -> bytes:
        if not self._source or ref != self._source.image_ref:
            raise PermissionError("unknown_image")
        return self._approved_image()

    def review(
        self, task: TaskState, action: Action, observation: Observation
    ) -> Literal["ALLOW", "DENY"]:
        """Trade the source upload grant for a single exact input permission."""
        granted = self.grant()
        self._revoke()
        if (
            not granted
            or granted.observation is not observation
            or task.task_id != self.spec.task_id
            or task.instruction != self.spec.instruction
            or task.success_condition != self.spec.goal
        ):
            return "DENY"
        control = self._resolve_input(action, observation)
        if control is None or self.current_frame() is not observation:
            return "DENY"
        if control == "Confirm close" and self.spec.task_id == "T05":
            self.closing = (task, action, observation)
        self._control = control
        self.approved = action
        return "ALLOW"

    def permissions(self, action: Action, frame: Observation) -> InputPermissions:
        """Confirm the same event, reservation and focused destination per character."""
        if self.stopped():
            raise ControlBlocked("interrupted")
        if (
            self.approved != action
            or self._source is not frame
            or self.current_frame() is not frame
            or self._control is None
            or self._resolve_input(action, frame) != self._control
            or self.current_frame() is not frame
        ):
            raise ControlBlocked("context_changed")
        if self.stopped():
            raise ControlBlocked("interrupted")
        return InputPermissions(
            approved_action=action,
            source=frame,
            current=frame,
            authorized=True,
            accessibility=True,
            confirmed=True,
        )

    def execute(
        self, action: Action, observation: Observation, *, dry_run: bool = True
    ) -> ActionResult:
        """Use only the controlled executor with the in-memory event endpoints."""
        try:
            return self.controller.execute(action, observation, dry_run=dry_run)
        finally:
            self.inputs = self.driver.completed
            self._revoke()

    def verify(
        self,
        task: TaskState,
        before: Observation,
        action: Action,
        result: ActionResult | None,
        after: Observation | None,
    ) -> Feedback:
        """Check a preapproved close against fresh pixels in the control window."""

        def closed(state: TaskState, frame: Observation) -> bool | None:
            if (
                self.closing != (state, action, before)
                or before is not self._source
                or self.spec.task_id != "T05"
                or before.window_id != TARGET
                or frame.window_id != CONTROL
                or self.current_frame() is not frame
                or self.approved is not None
                or self._grant is not None
            ):
                return None
            screen = rows(self.images[frame.image_ref])
            return screen[:2] == (strip(CONTROL), strip("Open: " + CONTROL))

        return VisualVerifier(goal=closed).verify(task, before, action, result, after)
