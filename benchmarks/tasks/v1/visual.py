"""Single-frame synthetic decisions and separate visual feedback, without app probes."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

from benchmarks.tasks.v1.surface import (
    BUTTON,
    FOCUSED,
    LINK,
    ROW,
    WIDTH,
    document_lines,
    rows,
    strip,
)
from deskagent.feedback.verifier import VisualVerifier
from deskagent.models.parser import parse_action
from deskagent.schemas import (
    Action,
    ActionResult,
    Feedback,
    ModelResponse,
    Observation,
    TaskState,
)
from deskagent.schemas.action import ClickAction, FinishAction, Point, TypeAction


def _color(row: bytes, color: str) -> bool:
    return row[:3] == bytes.fromhex(color[1:])


def _arguments(task: TaskState) -> list[str]:
    return re.findall("「([^」]+)」", task.instruction)


@dataclass
class VisualReplay:
    """Select a single visible affordance. Only the current image is resolved."""

    resolve: Callable[[str], bytes]
    read_reply: Callable[[tuple[bytes, ...]], str | None]
    link_colors: tuple[str, ...] = (LINK,)
    predictions: int = 0

    def locate_element(self, observation: Observation, target: str) -> Point | None:
        """Match a single visible button, without an element table."""
        template = strip(target, BUTTON)
        for i, row in enumerate(rows(self.resolve(observation.image_ref))):
            if row == template:
                return Point(x=WIDTH // 2, y=i * ROW + ROW // 2)
        return None

    def _choose(self, task: TaskState, frame: Observation) -> Action:
        screen = rows(self.resolve(frame.image_ref))
        args = _arguments(task)
        identity = dict(
            action_id=f"a-{frame.frame_id}",
            frame_id=frame.frame_id,
            target="visible control",
            expected_effect="visual update",
        )
        if any(_color(row, FOCUSED) for row in screen):
            return Action.model_validate(
                dict(identity, action="type", parameters={"text": args[-1]})
            )
        reply = self.read_reply(screen[:3])
        if reply is not None:
            return Action.model_validate(
                dict(identity, action="finish", parameters={"result": reply})
            )
        buttons = [i for i, row in enumerate(screen) if _color(row, BUTTON)]
        if len(buttons) > 1:
            buttons = [i for i in buttons if screen[i] == strip(args[0], BUTTON)]
        links = [
            i
            for i, row in enumerate(screen)
            if any(_color(row, color) for color in self.link_colors)
        ]
        if not buttons and not links:
            return Action.model_validate(
                dict(identity, action="ask_user", parameters={"reason": "no match"})
            )
        y = (buttons or links)[0] * ROW + ROW // 2
        body = (
            '<seed:tool_call><function name="click">'
            '<parameter name="point" string="true">'
            f"<point>500 {round(y * 1000 / frame.pixel_height)}</point>"
            "</parameter></function></seed:tool_call>"
        )
        return parse_action(
            body,
            observation=frame,
            action_id=identity["action_id"],
            target=identity["target"],
            expected_effect=identity["expected_effect"],
        )

    def predict_action(
        self, task: TaskState, observation: Observation
    ) -> ModelResponse:
        """Produce exactly one local prediction with the current frame identity."""
        start = perf_counter()
        self.predictions += 1
        action = self._choose(task, observation)
        return ModelResponse(
            task_id=task.task_id,
            frame_id=observation.frame_id,
            request_id=f"r-{observation.frame_id}",
            model_id="visual-replay-v1",
            action=action,
            latency_ms=(perf_counter() - start) * 1000,
        )


def _goal(task: TaskState, action: Action, screen: tuple[bytes, ...]) -> bool | None:
    # Compare visible pixels alone. Never query the independent app snapshot.
    args = _arguments(task)
    if task.task_id in ("T01", "T02") and screen[2] == strip("ready"):
        if task.task_id == "T01":
            return screen[:2] == (strip(args[0]), strip("Atlas 01"))
        return screen[1] == strip("Lunar Atlas 01")
    if task.task_id == "T03" and isinstance(action.root, FinishAction):
        projected = document_lines(action.root.parameters.result)
        return screen[:3] == (strip(args[0]), *projected)
    if task.task_id == "T04" and screen[1] == strip("Draft"):
        return screen[:3] == (strip(args[0]), strip("Draft"), strip(args[1]))
    return None


def _effect(
    action: Action, old: tuple[bytes, ...], new: tuple[bytes, ...]
) -> bool | None:
    request = action.root
    if isinstance(request, TypeAction):
        return strip(request.parameters.text) in new
    if isinstance(request, ClickAction) and isinstance(request.parameters, Point):
        clicked = old[int(request.parameters.y) // ROW]
        if clicked == strip("Search", BUTTON):
            return any(_color(row, LINK) for row in new)
        if clicked == strip("Close", BUTTON):
            return strip("Confirm close", BUTTON) in new
        if clicked == strip("Chrome", BUTTON):
            return strip("Address", BUTTON) in new
        if clicked == strip("sample.txt", BUTTON):
            return new[0] == strip("sample.txt") and any(new[1])
        if clicked == strip("Echo-04", BUTTON):
            return new[0] == strip("Echo-04") and strip("Message", BUTTON) in new
        if clicked in (strip(name, BUTTON) for name in ("Address", "Query", "Message")):
            return any(_color(row, FOCUSED) for row in new)
    return None


@dataclass(frozen=True)
class ScreenChecks:
    """Bind the candidate locally so finish text must match a new visual observation."""

    resolve: Callable[[str], bytes]

    def verify(
        self,
        task: TaskState,
        before: Observation,
        action: Action,
        result: ActionResult | None,
        after: Observation | None,
    ) -> Feedback:
        """Delegate scope, freshness and verdict handling to VisualVerifier."""
        verifier = VisualVerifier(
            goal=lambda state, frame: _goal(
                state, action, rows(self.resolve(frame.image_ref))
            ),
            effect=lambda candidate, a, b: _effect(
                candidate,
                rows(self.resolve(a.image_ref)),
                rows(self.resolve(b.image_ref)),
            ),
        )
        return verifier.verify(task, before, action, result, after)
