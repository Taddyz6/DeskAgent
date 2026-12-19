"""Bind the installed CLI to one synthetic square, with no desktop or transport."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from time import time
from typing import Literal
from uuid import uuid4

from PIL import Image

from deskagent.agent.core import ReactLoop
from deskagent.agent.state import advance
from deskagent.feedback.verifier import VisualVerifier
from deskagent.models.base import UploadGrant
from deskagent.models.budget import RequestBudget
from deskagent.models.mock import MockGUIModel
from deskagent.models.parser import parse_action
from deskagent.safety.validator import ActionValidator
from deskagent.schemas import Action, ActionResult, Observation, TaskState
from deskagent.schemas.action import ClickAction, Point
from deskagent.schemas.observation import LogicalBounds

_BOUNDS = LogicalBounds(x=0, y=0, width=64, height=64)
_BLUE = (0, 0, 255)
_AMBER = (255, 160, 0)
_GREEN = (0, 180, 0)
_CENTER_CLICK = (
    '<seed:tool_call><function name="click"><parameter name="point" string="true">'
    "<point>500 500</point></parameter></function></seed:tool_call>"
)


class _Square:
    """Each invocation owns its images, simulated dispatch ledger and stop probe."""

    def __init__(self, instruction: str) -> None:
        self._instruction = instruction
        self._color = _BLUE
        self._images: dict[str, bytes] = {}
        self.current: Observation | None = None
        self._stopped: Callable[[], bool] = lambda: True
        self.model = MockGUIModel(
            enabled=True,
            model_id="offline-square",
            content=_CENTER_CLICK,
            parse_action=parse_action,
            current_grant=self._grant,
            resolve_image=self._images.__getitem__,
            # Two local parser replays. These rates are synthetic units only.
            budget=RequestBudget(
                max_attempts=2,
                limit_fen=2,
                input_token_bound=1,
                output_token_bound=1,
                input_fen_per_million=1,
                output_fen_per_million=1,
            ),
        )

    @contextmanager
    def session(self, stopped: Callable[[], bool]) -> Iterator[None]:
        """Drop the frame and stop probe before publishing a state."""
        self._stopped = stopped
        try:
            yield
        finally:
            self._stopped = lambda: True
            self.current = None
            self._images.clear()

    def observe(self) -> Observation:
        """Freeze a separate PNG for each observation, including follow-ups."""
        image = Image.new("RGB", (64, 64), "white")
        image.paste(self._color, (24, 24, 40, 40))
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        frame = Observation(
            frame_id=uuid4().hex,
            image_ref=uuid4().hex,
            display_id="synthetic",
            pixel_width=64,
            pixel_height=64,
            logical_width=64,
            logical_height=64,
            origin_x=0,
            origin_y=0,
            active_app="mock",
            window_id="square",
            window_bounds=_BOUNDS,
            captured_at=time(),
            capture_ms=0,
        )
        self._images[frame.image_ref] = buffer.getvalue()
        self.current = frame
        return frame

    def _grant(self) -> UploadGrant | None:
        frame = self.current
        if self._stopped() or frame is None or not 0 <= time() - frame.captured_at <= 5:
            return None
        return UploadGrant(
            observation=frame,
            region=_BOUNDS,
            instruction=self._instruction,
            png_sha256=sha256(self._images[frame.image_ref]).hexdigest(),
            redacted=True,
        )

    def allow_model_request(self, task: TaskState, observation: Observation) -> bool:
        """Permit only this synthetic frame and its bound instruction."""
        return self.current is observation and task.instruction == self._instruction

    def review(
        self, task: TaskState, action: Action, observation: Observation
    ) -> Literal["ALLOW", "DENY"]:
        """The replay supports one parsed center click on the current frame."""
        request = action.root
        if (
            self.allow_model_request(task, observation)
            and isinstance(request, ClickAction)
            and request.action == "click"
            and request.frame_id == observation.frame_id
            and request.coordinate_space == "model_pixels"
            and request.parameters == Point(x=32, y=32)
        ):
            return "ALLOW"
        return "DENY"

    def execute(
        self, action: Action, observation: Observation, *, dry_run: bool = True
    ) -> ActionResult:
        """Only mutate the in-memory square on explicit replay."""
        if self._stopped() or observation is not self.current:
            raise PermissionError
        if not dry_run:
            self._color = _AMBER if self._color == _BLUE else _GREEN
        return ActionResult(
            action_id=action.root.action_id,
            frame_id=observation.frame_id,
            status="DRY_RUN" if dry_run else "EXECUTED",
            execute_ms=0,
        )

    def pixel(self, frame: Observation) -> object:
        """Sample the frozen frame independently of the model response."""
        with Image.open(BytesIO(self._images[frame.image_ref])) as image:
            return image.getpixel((32, 32))


def square_loop(instruction: str, *, replay: bool) -> ReactLoop:
    """Build one task-local loop. Read its evidence from the captured PNGs."""
    square = _Square(instruction)
    return ReactLoop(
        perception=square,
        model=square.model,
        executor=square,
        validator=ActionValidator(),
        policy=square,
        advance=advance,
        verifier=VisualVerifier(
            goal=lambda task, after: True if square.pixel(after) == _GREEN else None,
            effect=lambda action, before, after: (
                square.pixel(before) == _BLUE and square.pixel(after) == _AMBER
            ),
        ),
        session=square.session,
        current=lambda: square.current,
        attempt_history=lambda: tuple(a.usage for a in square.model.budget.history),
        execution_enabled=replay,
    )


def locate_square(target: str) -> Point | None:
    """Resolve the supported target in raw pixels, without an executor."""
    if target.strip().casefold() not in {"蓝色方块", "blue square"}:
        return None
    square = _Square(target)
    with square.session(lambda: False):
        frame = square.observe()
        point = square.model.locate_element(frame, target)
        if (
            point
            and 0 <= point.x < frame.pixel_width
            and 0 <= point.y < frame.pixel_height
        ):
            return point
        return None
