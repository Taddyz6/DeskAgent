"""Shared offline model port, frame-bound upload checks and retry accounting."""

import re
import zlib
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from math import isfinite
from struct import unpack_from
from time import perf_counter
from typing import Protocol
from uuid import uuid4

from PIL import Image

from deskagent.models.budget import RequestBudget
from deskagent.schemas import Action, ModelResponse, Observation, TaskState
from deskagent.schemas.action import ClickAction, Point
from deskagent.schemas.observation import LogicalBounds
from deskagent.schemas.task import TokenUsage


class ActionParser(Protocol):
    """P2-STEP injects the parser. A rejected message raises ValueError."""

    def __call__(
        self,
        content: str,
        *,
        observation: Observation,
        action_id: str,
        target: str,
        expected_effect: str,
    ) -> Action: ...


@dataclass(frozen=True, repr=False)
class Completion:
    """Transient untrusted message body and verified counts. Never log the body."""

    content: str | None
    usage: TokenUsage | None
    total_tokens: int | None = None
    response_issue: str | None = None

    def __post_init__(self) -> None:
        if self.usage is None:
            return
        for part, full in (
            (self.usage.cached_tokens, self.usage.input_tokens),
            (self.usage.reasoning_tokens, self.usage.output_tokens),
        ):
            if part is not None and full is not None and part > full:
                raise ValueError("invalid token detail")


@dataclass(frozen=True, kw_only=True, repr=False)
class UploadGrant:
    """Trusted approval for one reviewed instruction and transformed PNG.

    The whole capture must fit the permitted logical region on this display.
    Only grant already sanitized data. Never derive approval from a reply.
    """

    observation: Observation
    region: LogicalBounds
    instruction: str
    png_sha256: str
    redacted: bool = False

    def rejection(self, observation: Observation, instruction: str) -> str | None:
        """Return a safe denial code before resolving the opaque image handle."""
        if observation != self.observation:
            return "stale_frame"
        region = self.region
        if not (
            region.x <= observation.origin_x
            and region.y <= observation.origin_y
            and Fraction(observation.origin_x) + Fraction(observation.logical_width)
            <= Fraction(region.x) + Fraction(region.width)
            and Fraction(observation.origin_y) + Fraction(observation.logical_height)
            <= Fraction(region.y) + Fraction(region.height)
        ):
            return "outside_region"
        if self.redacted is not True or instruction != self.instruction:
            return "privacy_denied"
        return None


def _model_size(frame: Observation) -> tuple[int, int]:
    transform = frame.capture_transform
    if transform is None:
        return frame.pixel_width, frame.pixel_height
    return transform.model_width, transform.model_height


def _pixel_png(png: bytes, size: tuple[int, int]) -> bool:
    """Check framing and the entire compressed stream before decoding with Pillow.

    Accept non-interlaced 8-bit grayscale or truecolor, with optional alpha.
    An approved digest identifies bytes but does not guarantee a pixel-only PNG.
    """
    if not png.startswith(b"\x89PNG\r\n\x1a\n"):
        return False
    data = memoryview(png)
    pos = 8
    remaining = 0
    decoder = zlib.decompressobj()
    while pos + 12 <= len(data):
        length, kind = unpack_from(">I4s", data, pos)
        end = pos + 8 + length
        if end + 4 > len(data):
            return False
        if zlib.crc32(data[pos + 4 : end]) != int.from_bytes(data[end : end + 4]):
            return False
        payload = data[pos + 8 : end]
        if pos == 8:
            if kind != b"IHDR" or length != 13:
                return False
            width, height, depth, color = unpack_from(">IIBB", payload)
            channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(color)
            if (width, height) != size or depth != 8 or not channels:
                return False
            if payload[10:] != b"\0\0\0":
                return False
            if Image.MAX_IMAGE_PIXELS and width * height > Image.MAX_IMAGE_PIXELS:
                return False
            # One filter byte per row. Limit expansion to one byte past the bound.
            remaining = height * (1 + channels * width)
        elif kind == b"IDAT":
            remaining -= len(decoder.decompress(payload, remaining + 1))
            if remaining < 0 or decoder.unused_data or decoder.unconsumed_tail:
                return False
        elif kind == b"IEND":
            return (
                length == 0 and end + 4 == len(data) and decoder.eof and remaining == 0
            )
        else:
            return False
        pos = end + 4
    return False


def _screenshot_point(action: Action, frame: Observation) -> Point | None:
    """Invert a P0 GUI click, excluding padding and both far edges."""
    click = action.root
    if not isinstance(click, ClickAction) or not isinstance(click.parameters, Point):
        return None
    x, y = click.parameters.x, click.parameters.y
    width, height = _model_size(frame)
    transform = frame.capture_transform
    if click.coordinate_space == "normalized_1000":
        # Seed GUI mode 1 rounds on the full model image, before removing padding.
        if not x.is_integer() or not y.is_integer():
            return None
        x, y = round(x * width / 1000), round(y * height / 1000)
    elif click.coordinate_space not in ("model_pixels", "screenshot_pixels"):
        return None

    if transform is not None:
        crop = transform.crop
        if click.coordinate_space != "screenshot_pixels":
            x -= transform.pad_left
            y -= transform.pad_top
            width -= transform.pad_left + transform.pad_right
            height -= transform.pad_top + transform.pad_bottom
            if not (0 <= x < width and 0 <= y < height):
                return None
            x = crop.x + x * crop.width / width
            y = crop.y + y * crop.height / height
        if not (
            crop.x <= x < crop.x + crop.width and crop.y <= y < crop.y + crop.height
        ):
            return None
    if 0 <= x < frame.pixel_width and 0 <= y < frame.pixel_height:
        return Point(x=x, y=y)
    return None


@dataclass(frozen=True, kw_only=True, repr=False)
class BaseGUIModel(ABC):
    """Implement GUIModel with a shared budget for prediction and location.

    current_grant must reflect the current frame and revocation state at each
    attempt. resolve_image returns the already transformed model PNG.
    The injected clock measures the whole call, including authorization waits.
    A separate monotonic timer bounds each prepared send.
    """

    model_id: str
    budget: RequestBudget
    current_grant: Callable[[], UploadGrant | None]
    resolve_image: Callable[[str], bytes]
    parse_action: ActionParser
    enabled: bool = False
    timeout_s: float = 10.0
    max_retries: int = 0
    clock: Callable[[], float] = perf_counter

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not re.fullmatch(
            r"[A-Za-z0-9._-]{1,128}", self.model_id
        ):
            raise ValueError("invalid local model ID")
        if type(self.timeout_s) not in (int, float) or not (
            isfinite(self.timeout_s) and self.timeout_s > 0
        ):
            raise ValueError("invalid timeout")
        if type(self.max_retries) is not int or not 0 <= self.max_retries <= 3:
            raise ValueError("expected zero to three retries")

    def _probe_grant(self) -> UploadGrant | None:
        try:
            return self.current_grant()
        except Exception as error:
            # The host may signal cancellation with its own exception type.
            raise ValueError("grant unavailable") from error

    def _approved_png(
        self, frame: Observation, instruction: str
    ) -> tuple[UploadGrant, bytes] | str:
        if self.enabled is not True:
            return "disabled"
        try:
            grant = self._probe_grant()
            if not isinstance(grant, UploadGrant):
                return "not_authorized"
            denial = grant.rejection(frame, instruction)
            if denial:
                return denial
            png = self.resolve_image(frame.image_ref)
            if (
                not isinstance(png, bytes)
                or sha256(png).hexdigest() != grant.png_sha256
                or not _pixel_png(png, _model_size(frame))
            ):
                return "privacy_denied"
            with Image.open(BytesIO(png), formats=("PNG",)) as image:
                image.load()
                if image.size != _model_size(frame) or image.info:
                    return "privacy_denied"
            # Resolution/verification may outlive the current authorization.
            if not self._still_authorized(grant):
                return "not_authorized"
            return grant, png
        except (
            OSError,
            ValueError,
            LookupError,
            RuntimeError,
            SyntaxError,
            zlib.error,
            Image.DecompressionBombError,
        ):
            return "privacy_denied"

    def _still_authorized(self, grant: UploadGrant) -> bool:
        try:
            current = self._probe_grant()
        except ValueError:
            return False
        return (
            isinstance(current, UploadGrant)
            and current.redacted is True
            and current == grant
        )

    @abstractmethod
    def _prepare(self, instruction: str, png: bytes) -> Callable[[], Completion]:
        """Serialize locally. Only the returned callable may invoke transport."""

    def _attempt(
        self,
        task: TaskState,
        frame: Observation,
        grant: UploadGrant,
        send: Callable[[], Completion],
        start: float,
    ) -> tuple[Action | None, str | None, Completion | None]:
        try:
            reply = send()
        except TimeoutError:
            return None, "timeout", None
        except ConnectionError:
            return None, "connection_error", None
        except (OSError, RuntimeError):
            return None, "transport_error", None
        except ValueError:
            return None, "invalid_response", None

        timed_out = perf_counter() - start >= self.timeout_s
        if reply.usage is not None and not self.budget.check_usage(
            reply.usage, reply.total_tokens
        ):
            return None, "usage_exceeded", reply
        if reply.response_issue:
            return None, "invalid_response", reply
        if timed_out:
            return None, "timeout", reply
        if not self._still_authorized(grant):
            return None, "not_authorized", reply
        content = reply.content
        if not isinstance(content, str) or not content.strip():
            return None, "invalid_response", reply
        action_id = uuid4().hex
        try:
            action = self.parse_action(
                content,
                observation=frame,
                action_id=action_id,
                target=task.instruction,
                expected_effect=task.success_condition,
            )
        except (ValueError, RuntimeError):
            return None, "invalid_action", reply
        if (
            not isinstance(action, Action)
            or action.root.frame_id != frame.frame_id
            or action.root.action_id != action_id
            or (
                isinstance(action.root, ClickAction)
                and isinstance(action.root.parameters, Point)
                and _screenshot_point(action, frame) is None
            )
        ):
            return None, "invalid_action", reply
        return action, None, reply

    def predict_action(
        self, task: TaskState, observation: Observation
    ) -> ModelResponse:
        """Return a single candidate or a safe code, with total elapsed milliseconds."""
        start = self.clock()
        request_id = uuid4().hex
        action = None
        usage = None
        error: str | None = None
        for _ in range(self.max_retries + 1):
            approved = self._approved_png(observation, task.instruction)
            if isinstance(approved, str):
                error = approved
                break
            grant, png = approved
            try:
                send = self._prepare(task.instruction, png)
            except (ValueError, OSError, RuntimeError):
                error = "invalid_request"
                break
            ticket = self.budget.reserve(request_id)
            if ticket is None:
                error = "budget_exhausted"
                break
            # Never hold the budget lock during a host probe or transport call.
            index = self.budget.begin(
                ticket, authorize=lambda: self._still_authorized(grant)
            )
            if isinstance(index, str):
                error = index
                break
            # Exclude the final grant probe and lock wait. Only read the built-in
            # monotonic clock here, never invoke host callbacks before dispatch.
            attempt_start = perf_counter()
            action, error, reply = self._attempt(
                task, observation, grant, send, attempt_start
            )
            usage = reply.usage if reply else None
            self.budget.record(
                index,
                error=error,
                usage=usage,
                response_issue=reply.response_issue if reply else None,
                reported_total_tokens=reply.total_tokens if reply else None,
                latency_ms=(perf_counter() - attempt_start) * 1000,
            )
            if error not in ("timeout", "connection_error"):
                break
        return ModelResponse(
            task_id=task.task_id,
            request_id=request_id,
            frame_id=observation.frame_id,
            model_id=self.model_id,
            action=action,
            error=error,
            usage=usage,
            latency_ms=(self.clock() - start) * 1000,
        )

    def locate_element(self, observation: Observation, target: str) -> Point | None:
        """Request a single click and return its position in raw screenshot pixels."""
        try:
            task = TaskState(
                task_id=uuid4().hex,
                instruction=target,
                success_condition="Locate the target in this frame",
            )
        except ValueError:
            return None
        result = self.predict_action(task, observation)
        if result.action is None:
            return None
        return _screenshot_point(result.action, observation)
