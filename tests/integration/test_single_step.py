"""Replay one reviewed frame through the real parser, dry run and offline scorer."""

import json
import socket
from base64 import b64decode
from dataclasses import asdict, replace
from hashlib import sha256
from io import BytesIO
from time import perf_counter
from typing import Any
from unittest.mock import Mock

import pytest
from mss import ScreenShot
from PIL import Image
from pydantic import ValidationError

from deskagent.control.executor import ControlledExecutor
from deskagent.models.base import BaseGUIModel, UploadGrant
from deskagent.models.budget import RequestBudget
from deskagent.models.doubao import DoubaoGUIModel
from deskagent.models.mock import MockGUIModel
from deskagent.models.parser import parse_action
from deskagent.models.preview import StepPreview, preview_action
from deskagent.perception.coordinates import FrameCoordinates
from deskagent.perception.screenshot import Display, ScreenCapture
from deskagent.safety.validator import ActionValidator
from deskagent.schemas import Action, ModelResponse, Observation, TaskState
from deskagent.schemas.action import ClickAction, Point
from deskagent.schemas.observation import CaptureTransform, LogicalBounds, PixelCrop
from deskagent.schemas.task import StepRecord, TokenUsage
from experiments.grounding.baseline.metric import Prediction, score
from experiments.grounding.baseline.samples import Split, load_samples, render
from scripts import test_api as smoke

P0_PNG = b64decode(
    (smoke.FIXTURES / "blue_square.png.b64").read_bytes().strip(), validate=True
)
P0_REPLY = json.loads((smoke.FIXTURES / "gui.json").read_text(encoding="utf-8"))
CENTER = P0_REPLY["choices"][0]["message"]["content"]
P0_USAGE = TokenUsage(
    input_tokens=1300, output_tokens=50, cached_tokens=0, reasoning_tokens=10
)
RED = (255, 0, 0)
MAX_AGE_S = 5


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail immediately even if a future adapter tries to open a socket."""

    def deny(*args: object, **kwargs: object) -> None:
        pytest.fail("unexpected network access")

    for name in ("socket", "create_connection", "getaddrinfo"):
        monkeypatch.setattr(socket, name, deny)


class _Replay:
    """Own one synthetic original and its separately approved model PNG."""

    def __init__(
        self, frame: Observation, raw: Image.Image, png: bytes, instruction: str
    ) -> None:
        self.frame = self.current = frame
        self.now_s = frame.captured_at + 1
        self.cancelled = False
        self.images = {(frame.frame_id, frame.image_ref): raw}
        self.png = png
        self.resolve = Mock(side_effect={frame.image_ref: png}.__getitem__)
        self.task = TaskState(
            task_id="offline",
            instruction=instruction,
            success_condition="Independent window evidence required",
        )
        self.grant = UploadGrant(
            observation=frame,
            region=LogicalBounds(
                x=frame.origin_x,
                y=frame.origin_y,
                width=frame.logical_width,
                height=frame.logical_height,
            ),
            instruction=instruction,
            png_sha256=sha256(png).hexdigest(),
            redacted=True,
        )
        self.transport = Mock(side_effect=self._send)
        self.devices = Mock()
        clock = Mock(monotonic=perf_counter, wall_time=lambda: self.now_s)
        self.executor = Mock(
            wraps=ControlledExecutor(
                mouse=self.devices.mouse,
                keyboard=self.devices.keyboard,
                clipboard=self.devices.clipboard,
                permissions=self.devices.permissions,
                clock=clock,
            )
        )

    def current_grant(self) -> UploadGrant | None:
        """Recheck cancellation, ownership and the synthetic clock on every probe."""
        if self.cancelled or self.current != self.frame:
            return None
        if not 0 <= self.now_s - self.frame.captured_at <= MAX_AGE_S:
            return None
        return self.grant

    def _send(self, route: str, body: dict[str, Any], *, timeout_s: float) -> dict:
        assert timeout_s == 1
        assert set(body) == {"model", "messages", "stream"}
        if self.task.instruction == smoke.GUI_PROMPT:
            return smoke.fixture_completion(route, body)

        # Frozen center replay. Only the original instruction and encoded PNG
        # cross the adapter boundary. P0 usage does not describe these images.
        assert route == smoke.CHAT_PATH and body["model"] == "fixture-only"
        assert body["stream"] is False
        system, user = body["messages"]
        assert system == {"role": "system", "content": smoke.CLICK_PROMPT}
        assert user["role"] == "user"
        text, image = user["content"]
        assert text == {"type": "text", "text": self.task.instruction}
        prefix, data = image["image_url"]["url"].split(",", 1)
        assert prefix == "data:image/png;base64"
        assert b64decode(data, validate=True) == self.png
        return {"model": "fixture-only", "choices": P0_REPLY["choices"]}

    def gateway(
        self, *, mock_content: str | None = None, limit_fen: int = 2
    ) -> BaseGUIModel:
        """Give both adapters the same parser and synthetic one-fen attempt cost."""
        budget = RequestBudget(
            max_attempts=2,
            limit_fen=limit_fen,
            input_token_bound=10_000,
            output_token_bound=1_000,
            input_fen_per_million=60,
            output_fen_per_million=400,
        )
        options: dict[str, Any] = dict(
            model_id="fixture-only",
            enabled=True,
            budget=budget,
            current_grant=self.current_grant,
            resolve_image=self.resolve,
            parse_action=parse_action,
            timeout_s=1,
            max_retries=1,
        )
        if mock_content is not None:
            return MockGUIModel(content=mock_content, **options)
        return DoubaoGUIModel(
            transport=self.transport, system_prompt=smoke.CLICK_PROMPT, **options
        )

    def preview(self, action: Action) -> StepPreview:
        """The preview owns the only execution call in this step."""
        return preview_action(
            action,
            self.frame,
            current=None if self.cancelled else self.current,
            now_s=self.now_s,
            max_frame_age_s=MAX_AGE_S,
            images=self.images,
            validator=ActionValidator(),
            executor=self.executor,
        )

    def step(self, model: BaseGUIModel) -> tuple[ModelResponse, StepPreview | None]:
        """Stop before preview on any gateway or parser rejection."""
        response = model.predict_action(self.task, self.frame)
        assert response.frame_id == self.frame.frame_id
        assert response.task_id == self.task.task_id and response.raw_output_ref is None
        action = response.action
        if action is None:
            self.executor.execute.assert_not_called()
            return response, None

        assert response.error is None
        assert action.root.target == self.task.instruction
        assert action.root.expected_effect == self.task.success_condition
        preview = self.preview(action)
        self.executor.execute.assert_called_once_with(action, self.frame, dry_run=True)
        assert Action.model_validate_json(preview.action_json) == action
        assert preview.result is not None and preview.result.status == "DRY_RUN"
        assert preview.result.frame_id == action.root.frame_id == response.frame_id
        assert preview.result.action_id == action.root.action_id
        return response, preview

    def project(self, response: ModelResponse) -> Point:
        """Project the parsed model point using the original frame's geometry."""
        assert response.action is not None
        click = response.action.root
        assert isinstance(click, ClickAction) and isinstance(click.parameters, Point)
        assert click.coordinate_space == "model_pixels"
        assert click.frame_id == self.frame.frame_id
        return FrameCoordinates(self.frame).convert(
            click.parameters,
            click.coordinate_space,
            "screenshot_pixels",
            current=self.current,
        )

    def prediction(self, sample_id: str, response: ModelResponse) -> Prediction:
        """Retain the response frame and keep failed parses in the denominator."""
        return Prediction(
            sample_id=sample_id,
            frame_id=response.frame_id,
            coordinate_space="screenshot_pixels",
            point=None if response.action is None else self.project(response),
            parse_failed=response.error in {"invalid_response", "invalid_action"},
        )

    def check_attempts(self, model: BaseGUIModel, *errors: str | None) -> None:
        """Count mock attempts separately from calls to the local Chat transport."""
        budget = model.budget
        assert tuple(entry.error for entry in budget.history) == errors
        assert budget.attempts == len(errors)
        assert budget.reserved_microfen == len(errors) * 1_000_000
        expected = len(errors) if isinstance(model, DoubaoGUIModel) else 0
        assert self.transport.call_count == expected
        assert self.devices.mock_calls == []


@pytest.fixture
def square() -> _Replay:
    """Use the exact P0 prompt, PNG bytes and original coordinate convention."""
    assert sha256(P0_PNG).hexdigest() == smoke.PNG_SHA256
    with Image.open(BytesIO(P0_PNG)) as source:
        raw = source.convert("RGB")
    frame = Observation(
        frame_id="p0",
        image_ref="square",
        display_id="synthetic",
        pixel_width=64,
        pixel_height=64,
        logical_width=64,
        logical_height=64,
        origin_x=0,
        origin_y=0,
        captured_at=100,
        capture_ms=0,
    )
    return _Replay(frame, raw, P0_PNG, smoke.GUI_PROMPT)


@pytest.mark.parametrize("mock", [False, True], ids=["chat", "mock"])
def test_blue_square(square: _Replay, mock: bool) -> None:
    """Bind the same P0 click to a single preview and a separate location call."""
    model = square.gateway(mock_content=CENTER if mock else None)
    response, preview = square.step(model)
    square.check_attempts(model, None)
    assert preview is not None and response.action is not None
    assert response.usage == (None if mock else P0_USAGE)
    assert square.project(response) == Point(x=32, y=32)
    assert ActionValidator().points(response.action, square.frame) == ((32, 32),)
    assert preview.image.getpixel((32, 32)) == RED
    assert square.images[("p0", "square")].getpixel((32, 32)) == (0, 0, 255)
    assert model.locate_element(square.frame, square.task.instruction) == Point(
        x=32, y=32
    )
    square.check_attempts(model, None, None)
    first, second = model.budget.history
    assert first.request_id == response.request_id != second.request_id
    assert first.reported_total_tokens == (None if mock else 1350)
    assert square.executor.execute.call_count == 1


def _transformed(raw: Image.Image, transform: CaptureTransform) -> _Replay:
    """Feed synthetic BGRX bytes through P1 crop, resize, padding and PNG encoding."""
    bounds = LogicalBounds(x=-40, y=6, width=raw.width / 2, height=raw.height / 2)
    backend = Mock()
    backend.displays.return_value = (Display("synthetic", bounds, True),)
    backend.grab.return_value = ScreenShot.from_size(
        bytearray(raw.tobytes("raw", "BGRX")), *raw.size
    )
    capture = ScreenCapture(backend, wall_clock=lambda: 100)
    frame = capture.capture(transform=transform).observation
    backend.grab.assert_called_once_with(bounds)
    png = capture.resolve(frame.image_ref)
    with Image.open(BytesIO(png)) as model_image:
        assert model_image.size == (transform.model_width, transform.model_height)
        assert model_image.getpixel((0, 0)) == (0, 0, 0)
    return _Replay(frame, raw, png, "Click the synthetic target.")


def test_scaled_point_matches_exact_preview_and_location(square: _Replay) -> None:
    """A float just below 29 must not shift the dry-run marker to column 28."""
    raw = square.images[("p0", "square")].resize((58, 40))
    replay = _transformed(
        raw,
        CaptureTransform(
            crop=PixelCrop(x=0, y=0, width=58, height=40),
            model_width=50,
            model_height=60,
            pad_top=10,
            pad_bottom=10,
        ),
    )
    model = replay.gateway()
    response, preview = replay.step(model)
    assert response.action is not None and preview is not None
    assert response.action.root.parameters == Point(x=25, y=30)
    point = replay.project(response)
    assert (point.x, point.y) == pytest.approx((29, 20), abs=1e-12)
    assert ActionValidator().points(response.action, replay.frame) == ((-26, 16),)
    assert preview.image.size == (58, 40)
    assert preview.image.getpixel((29, 20)) == RED
    # Check the vertical arm too. Adjacent centers share horizontal red pixels.
    assert preview.image.getpixel((29, 21)) == RED
    assert preview.image.getpixel((28, 21)) != RED
    replay.check_attempts(model, None)
    assert model.locate_element(replay.frame, replay.task.instruction) == Point(
        x=29, y=20
    )
    replay.check_attempts(model, None, None)


@pytest.mark.parametrize(
    ("seed", "raw_xy", "desktop"),
    [
        ("167 100", (8, 12), (-36, 12)),
        ("800 850", (47.9, 43.875), (-17, 27)),
        ("133 500", None, None),  # left padding
        ("833 500", None, None),  # exclusive right edge
        ("500 50", None, None),  # top padding
        ("500 900", None, None),  # exclusive bottom edge
    ],
)
def test_cropped_half_open_content(
    square: _Replay,
    seed: str,
    raw_xy: tuple[float, float] | None,
    desktop: tuple[int, int] | None,
) -> None:
    """Round in the padded model image before mapping into the original."""
    replay = _transformed(
        square.images[("p0", "square")],
        CaptureTransform(
            crop=PixelCrop(x=8, y=12, width=42, height=34),
            model_width=30,
            model_height=20,
            pad_left=5,
            pad_right=5,
            pad_top=2,
            pad_bottom=2,
        ),
    )
    model = replay.gateway(mock_content=CENTER.replace("500 500", seed))
    response, preview = replay.step(model)
    if raw_xy is None:
        assert response.error == "invalid_action" and preview is None
        replay.check_attempts(model, "invalid_action")
        return
    replay.check_attempts(model, None)
    assert preview is not None and response.action is not None
    point = replay.project(response)
    assert (point.x, point.y) == pytest.approx(raw_xy)
    assert ActionValidator().points(response.action, replay.frame) == (desktop,)
    assert preview.image.getpixel((int(raw_xy[0]), int(raw_xy[1]))) == RED


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("cancel", "not_authorized"),
        ("expired", "not_authorized"),
        ("changed", "not_authorized"),
        ("region", "outside_region"),
        ("unredacted", "privacy_denied"),
        ("instruction", "privacy_denied"),
        ("rgb_digest", "privacy_denied"),
        ("no_budget", "budget_exhausted"),
    ],
)
def test_denied_before_transport(square: _Replay, fault: str, error: str) -> None:
    """Reject unapproved input before any dispatch or non-refundable hold."""
    grant = square.grant
    if fault == "cancel":
        square.cancelled = True
    elif fault == "expired":
        square.now_s = square.frame.captured_at + MAX_AGE_S + 0.01
    elif fault == "changed":
        square.current = square.frame.model_copy(update={"frame_id": "next"})
    elif fault == "region":
        square.grant = replace(
            grant, region=LogicalBounds(x=0, y=0, width=63, height=64)
        )
    elif fault == "unredacted":
        square.grant = replace(grant, redacted=False)
    elif fault == "instruction":
        square.grant = replace(grant, instruction="Different intent")
    elif fault == "rgb_digest":
        rgb = square.images[("p0", "square")].tobytes()
        square.grant = replace(grant, png_sha256=sha256(rgb).hexdigest())

    model = square.gateway(limit_fen=0 if fault == "no_budget" else 2)
    response, preview = square.step(model)
    assert response.error == error and response.usage is None and preview is None
    row = square.prediction("denied", response)
    assert row.point is None and not row.parse_failed
    square.check_attempts(model)
    if fault not in {"rgb_digest", "no_budget"}:
        square.resolve.assert_not_called()


def test_revocation_while_resolving_png(square: _Replay) -> None:
    """Even approved bytes cannot be dispatched after the host cancels."""

    def resolve(ref: str) -> bytes:
        assert ref == square.frame.image_ref
        square.cancelled = True
        return P0_PNG

    square.resolve.side_effect = resolve
    model = square.gateway()
    response, preview = square.step(model)
    assert response.error == "not_authorized" and preview is None
    square.resolve.assert_called_once_with(square.frame.image_ref)
    square.check_attempts(model)


@pytest.mark.parametrize(
    ("fault", "error", "attempts"),
    [
        ("retry", None, ("timeout", None)),
        ("timeout", "timeout", ("timeout", "timeout")),
        ("budget", "budget_exhausted", ("timeout",)),
        ("cancel", "not_authorized", ("timeout",)),
        ("changed", "not_authorized", ("timeout",)),
        ("revoked", "not_authorized", ("not_authorized",)),
    ],
)
def test_retry_rechecks_grant_and_budget(
    square: _Replay, fault: str, error: str | None, attempts: tuple[str | None, ...]
) -> None:
    """Revoke during a send or at timeout. An attempt already sent stays charged."""

    def send(route: str, body: dict, *, timeout_s: float) -> dict:
        reply = square._send(route, body, timeout_s=timeout_s)
        if fault == "revoked":
            square.cancelled = True
            return reply
        if fault == "cancel":
            square.cancelled = True
        elif fault == "changed":
            square.current = square.frame.model_copy(update={"image_ref": "next"})
        if square.transport.call_count == 1 or fault == "timeout":
            raise TimeoutError
        return reply

    square.transport.side_effect = send
    model = square.gateway(limit_fen=1 if fault == "budget" else 2)
    response, preview = square.step(model)
    assert response.error == error
    assert (preview is not None) == (error is None)
    square.check_attempts(model, *attempts)
    assert {entry.request_id for entry in model.budget.history} == {response.request_id}
    for entry in model.budget.history:
        assert entry.latency_ms is not None and entry.latency_ms >= 0
        assert entry.usage == (None if entry.error == "timeout" else P0_USAGE)


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("choices", "invalid_response"),
        ("wrong_model", "invalid_response"),
        ("double", "invalid_action"),
        ("finish", "invalid_action"),
        ("missing", "invalid_action"),
        ("999 500", "invalid_action"),
        ("500 999", "invalid_action"),
        ("1000 500", "invalid_action"),
    ],
)
def test_untrusted_reply_stops_before_preview(
    square: _Replay, fault: str, error: str
) -> None:
    """Distinguish envelope failures from malformed or out-of-bounds actions."""

    def send(route: str, body: dict, *, timeout_s: float) -> dict:
        reply = square._send(route, body, timeout_s=timeout_s)
        if fault == "choices":
            reply["choices"] *= 2
        elif fault == "wrong_model":
            reply["model"] = "different"
        else:
            reply["choices"][0]["message"]["content"] = {
                "double": CENTER + CENTER,
                "finish": "finish: task completed",
                "missing": CENTER.replace("<point>500 500</point>", ""),
            }.get(fault, CENTER.replace("500 500", fault))
        return reply

    square.transport.side_effect = send
    model = square.gateway()
    response, preview = square.step(model)
    assert response.error == error and preview is None
    assert response.usage == P0_USAGE
    row = square.prediction("malformed", response)
    assert row.point is None and row.parse_failed
    square.check_attempts(model, error)


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("changed", "stale_frame"),
        ("expired", "stale_frame"),
        ("cancel", "stale_frame"),
        ("wrong_action_frame", "invalid_preview_action"),
        ("image_key", "missing_or_mismatched_image"),
        ("window", "invalid_preview_action"),
    ],
)
def test_recheck_before_dry_run(square: _Replay, fault: str, error: str) -> None:
    """A valid prediction alone cannot authorize a stale or unsafe preview."""
    if fault == "window":
        window = LogicalBounds(x=0, y=0, width=32, height=64)
        frame = square.frame.model_copy(update={"window_bounds": window})
        square = _Replay(
            frame, square.images[("p0", "square")], P0_PNG, smoke.GUI_PROMPT
        )
    model = square.gateway()
    response = model.predict_action(square.task, square.frame)
    action = response.action
    assert action is not None
    if fault == "changed":
        square.current = square.frame.model_copy(update={"frame_id": "next"})
    elif fault == "expired":
        square.now_s = square.frame.captured_at + MAX_AGE_S + 0.01
    elif fault == "cancel":
        square.cancelled = True
    elif fault == "wrong_action_frame":
        action = Action.model_validate({**action.model_dump(), "frame_id": "other"})
    elif fault == "image_key":
        square.images = {("another", "square"): square.images[("p0", "square")]}
    with pytest.raises(ValueError, match=f"^{error}$"):
        square.preview(action)
    square.check_attempts(model, None)
    square.executor.execute.assert_not_called()


def test_internal_finish_requires_independent_evidence(square: _Replay) -> None:
    """A local finish request supplies neither desktop input nor proof of success."""
    action = Action.model_validate(
        dict(
            action="finish",
            action_id="end",
            frame_id=square.frame.frame_id,
            target="square",
            expected_effect="verified",
            parameters={"result": "done"},
        )
    )
    preview = square.preview(action)
    assert preview.result is None
    square.executor.execute.assert_not_called()
    with pytest.raises(
        ValidationError, match="SUCCESS requires final passing evidence"
    ):
        TaskState.model_validate(
            {
                **square.task.model_dump(),
                "status": "SUCCESS",
                "current_step": 1,
                "action_history": (StepRecord(action=action),),
            }
        )


@pytest.mark.parametrize(("split", "count"), [("dev", 11), ("test", 5)])
def test_frozen_center_replay(split: Split, count: int) -> None:
    """Replay the same P0 center body on every input, without access to labels."""
    rows = []
    gateway_ms = dry_run_ms = step_ms = 0.0
    attempts = reserved = previews = 0
    for sample in load_samples(split):
        with render(sample) as raw, BytesIO() as stream:
            raw.save(stream, format="PNG")
            replay = _Replay(
                sample.observation, raw, stream.getvalue(), sample.instruction
            )
            assert sample.instruction != smoke.GUI_PROMPT
            model = replay.gateway()
            start = perf_counter()
            response, preview = replay.step(model)
            step_ms += (perf_counter() - start) * 1000
            assert response.usage is None
            gateway_ms += response.latency_ms
            attempts += model.budget.attempts
            reserved += model.budget.reserved_microfen
            row = replay.prediction(sample.sample_id, response)
            rows.append(row)
            replay.check_attempts(model, response.error)
            if preview is not None:
                assert preview.result is not None and row.point is not None
                assert row.point == Point(x=raw.width / 2, y=raw.height / 2)
                assert preview.image.getpixel((raw.width // 2, raw.height // 2)) == RED
                dry_run_ms += preview.result.execute_ms
                previews += 1

    report = score(split, rows, model_version="step-center-v1")
    print(
        json.dumps(
            {
                **asdict(report),
                "attempts": attempts,
                "reserved_microfen": reserved,
                "previews": previews,
                "gateway_ms": gateway_ms,
                "dry_run_ms": dry_run_ms,
                "step_ms": step_ms,
            },
            sort_keys=True,
        )
    )
    assert report.sample_version == "synthetic-v1"
    assert report.overall.total == len(rows) == attempts == previews == count
    assert reserved == count * 1_000_000
    # Hand-check the frozen output only after every prediction is collected.
    hits = {"blue-square", "title"} if split == "dev" else set()
    assert {key for key, outcome in report.outcomes.items() if outcome == "hit"} == hits
    assert report.overall.hits == len(hits)
    assert report.overall.failures == {"miss": count - len(hits)}
    for groups in (report.by_app, report.by_size, report.by_control):
        assert sum(group.hits for group in groups.values()) == report.overall.hits
        assert sum(group.total for group in groups.values()) == count
