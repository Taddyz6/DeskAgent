"""Parse the single-click subset of the Seed GUI loop used by P0-API."""

import re

from deskagent.perception.coordinates import FrameCoordinates
from deskagent.schemas import Action, Observation
from deskagent.schemas.action import ClickAction, Point

# Match the entire P0 prompt grammar, without XML expansion or action recovery.
# The separate pure-grounding prompt has a different interval and precision.
_MAX_CONTENT_CHARS = 4096
_SEED_CLICK = re.compile(
    r'[ \t\r\n]*<seed:tool_call>[ \t\r\n]*<function name="click">[ \t\r\n]*'
    r'<parameter name="point" string="true">[ \t\r\n]*'
    r"<point>([0-9]{1,3}) ([0-9]{1,3})</point>[ \t\r\n]*"
    r"</parameter>[ \t\r\n]*</function>[ \t\r\n]*</seed:tool_call>[ \t\r\n]*"
)


def _model_point(x: int, y: int, observation: Observation) -> Point:
    transform = observation.capture_transform
    width = transform.model_width if transform else observation.pixel_width
    height = transform.model_height if transform else observation.pixel_height
    # Seed rounds on the whole model image. Even 999 may round past its edge.
    point = Point(x=round(x * width / 1000), y=round(y * height / 1000))
    # Validate against the unpadded region. Preserve the integer model point
    # so P1 can project exactly to the desktop without a float intermediate.
    FrameCoordinates(observation).convert(
        point, "model_pixels", "screenshot_pixels", current=observation
    )
    return point


def parse_action(
    content: str,
    *,
    observation: Observation,
    action_id: str,
    target: str,
    expected_effect: str,
) -> Action:
    """Bind one GUI message body to local intent and the source observation.

    Return a candidate in model image pixels. The caller must still validate
    against the current frame. Unsupported formats, invalid fields and points
    outside model content raise ValueError without echoing the input.
    """
    if not isinstance(content, str) or len(content) > _MAX_CONTENT_CHARS:
        raise ValueError("invalid_action_body")
    match = _SEED_CLICK.fullmatch(content)
    if match is None:
        raise ValueError("unsupported_action_body")
    if not isinstance(observation, Observation):
        raise ValueError("invalid_observation")
    try:
        # Recheck replay records, including copies built without validation.
        frame = Observation.model_validate(observation.model_dump(warnings=False))
        point = _model_point(int(match[1]), int(match[2]), frame)
        return Action(
            ClickAction(
                action="click",
                action_id=action_id,
                frame_id=frame.frame_id,
                target=target,
                expected_effect=expected_effect,
                parameters=point,
                coordinate_space="model_pixels",
            )
        )
    except (ValueError, OverflowError):
        # Pydantic exceptions can include the full target or expected effect.
        raise ValueError("invalid_action_candidate") from None
