"""Evidence required from the trusted local host immediately before desktop input."""

from dataclasses import dataclass
from typing import Literal, get_args

from deskagent.safety.validator import validate_desktop_point
from deskagent.schemas import Action, Observation


_Reason = Literal[
    "cancelled",
    "interrupted",
    "step_limit",
    "driver_preflight",
    "invalid_execution_mode",
    "invalid_action",
    "orchestrator_request",
    "repeat_action_or_frame",
    "fresh_frame_required",
    "stale_frame",
    "permission_denied",
    "confirmation_required",
    "clipboard_denied",
    "user_lock_required",
    "missing_window",
    "context_changed",
    "missing_cursor",
    "cursor_changed",
    "cursor_out_of_region",
    "approval_mismatch",
]


class ControlBlocked(ValueError):
    """A local safety check refused the action with a redacted category code."""

    def __init__(self, reason: _Reason) -> None:
        if reason not in get_args(_Reason):
            raise ValueError("invalid_control_code")
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class InputPermissions:
    """Host decision for the exact Action and Observation passed to its probe.

    The host samples the current app, window and display geometry under the
    desktop lock. It may update the corresponding fields on the source
    Observation while preserving its frame ID and image reference. Authorization
    includes the target, allowed action and current reservation. Confirmation
    covers these exact parameters in this context. Clipboard access needs its
    own grant.
    """

    approved_action: Action
    source: Observation
    current: Observation
    authorized: bool = False
    accessibility: bool = False
    confirmed: bool = False
    clipboard: bool = False
    pointer: tuple[int, int] | None = None

    def check(
        self, action: Action, observation: Observation, *, needs_clipboard: bool
    ) -> None:
        """Refuse missing grants, changed focus/geometry and off-target scrolling."""
        if self.source is not observation or self.approved_action != action:
            raise ControlBlocked("approval_mismatch")
        if self.authorized is not True or self.accessibility is not True:
            raise ControlBlocked("permission_denied")
        if self.confirmed is not True:
            raise ControlBlocked("confirmation_required")
        if needs_clipboard and self.clipboard is not True:
            raise ControlBlocked("clipboard_denied")
        if not (
            observation.active_app
            and observation.window_id
            and observation.window_bounds
        ):
            raise ControlBlocked("missing_window")
        fields = {
            "frame_id",
            "image_ref",
            "active_app",
            "window_id",
            "window_bounds",
            "display_id",
            "origin_x",
            "origin_y",
            "logical_width",
            "logical_height",
            "pixel_width",
            "pixel_height",
            "capture_transform",
        }
        if self.current.model_dump(include=fields) != observation.model_dump(
            include=fields
        ):
            raise ControlBlocked("context_changed")
        if action.root.action == "scroll":
            if self.pointer is None:
                raise ControlBlocked("missing_cursor")
            try:
                validate_desktop_point(*self.pointer, observation)
            except ValueError as exc:
                raise ControlBlocked("cursor_out_of_region") from exc
