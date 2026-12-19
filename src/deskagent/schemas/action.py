"""One frame-bound action, discriminated by its public action name."""

from typing import Annotated, Literal, Self

from pydantic import ConfigDict, Field, RootModel, model_validator

from ._base import Description, Identifier, Record


CoordinateSpace = Literal[
    "normalized_1000", "model_pixels", "screenshot_pixels", "desktop_logical"
]


class Point(Record):
    x: float
    y: float


class Element(Record):
    element_id: Identifier


class Endpoints(Record):
    start: Point
    end: Point


class TextInput(Record):
    text: Annotated[str, Field(min_length=1, max_length=4096)]


class KeyChord(Record):
    keys: Annotated[tuple[Identifier, ...], Field(min_length=1, max_length=8)]


class Scroll(Record):
    direction: Literal["up", "down", "left", "right"]
    amount: Annotated[int, Field(gt=0, le=100)]


class Wait(Record):
    seconds: Annotated[float, Field(ge=0, le=30)]


class Finish(Record):
    result: Description


class AskUser(Record):
    reason: Description


class ActionRequest(Record):
    action_id: Identifier
    frame_id: Identifier
    target: Description
    expected_effect: Description


class ClickAction(ActionRequest):
    action: Literal["click"]
    parameters: Point | Element
    coordinate_space: CoordinateSpace | None = None


class PointerAction(ActionRequest):
    action: Literal["double_click", "right_click", "move"]
    parameters: Point
    coordinate_space: CoordinateSpace


class DragAction(ActionRequest):
    action: Literal["drag"]
    parameters: Endpoints
    coordinate_space: CoordinateSpace


class TypeAction(ActionRequest):
    action: Literal["type"]
    parameters: TextInput


class HotkeyAction(ActionRequest):
    action: Literal["hotkey"]
    parameters: KeyChord


class ScrollAction(ActionRequest):
    action: Literal["scroll"]
    parameters: Scroll


class WaitAction(ActionRequest):
    action: Literal["wait"]
    parameters: Wait


class FinishAction(ActionRequest):
    action: Literal["finish"]
    parameters: Finish


class AskUserAction(ActionRequest):
    action: Literal["ask_user"]
    parameters: AskUser


ActionVariant = Annotated[
    ClickAction
    | PointerAction
    | DragAction
    | TypeAction
    | HotkeyAction
    | ScrollAction
    | WaitAction
    | FinishAction
    | AskUserAction,
    Field(discriminator="action"),
]


class Action(RootModel[ActionVariant]):
    model_config = ConfigDict(strict=True, frozen=True, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_coordinate_space(self) -> Self:
        request = self.root
        if not isinstance(request, (ClickAction, PointerAction, DragAction)):
            return self
        space = request.coordinate_space
        if isinstance(request.parameters, Element):
            if space is not None:
                raise ValueError(
                    "element_id is frame-local and takes no coordinate_space"
                )
            return self
        if space is None:
            raise ValueError("point coordinates require coordinate_space")
        parameters = request.parameters
        points = (
            (parameters,)
            if isinstance(parameters, Point)
            else (parameters.start, parameters.end)
        )
        for point in points:
            if space != "desktop_logical" and (point.x < 0 or point.y < 0):
                raise ValueError("image coordinates must be nonnegative")
            if space == "normalized_1000" and (point.x >= 1000 or point.y >= 1000):
                raise ValueError("normalized coordinates must be below 1000")
        return self
