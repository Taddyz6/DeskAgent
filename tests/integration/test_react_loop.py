"""Run the visual loop against synthetic frames, a local ledger and fake input."""

import base64
import hashlib
import json
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib import import_module
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from typing import Literal

import pytest
from PIL import Image

from benchmarks.tasks.v1.catalog import MESSAGE, TASKS
from benchmarks.tasks.v1.evidence import Chat
from benchmarks.tasks.v1.replay import Replay as TaskReplay
from deskagent.agent.core import ReactLoop
from deskagent.agent.prompts import agentscope_context
from deskagent.control.executor import ControlledExecutor
from deskagent.feedback.verifier import VisualVerifier
from deskagent.models.base import UploadGrant
from deskagent.models.budget import RequestBudget
from deskagent.models.doubao import DoubaoGUIModel
from deskagent.models.parser import parse_action
from deskagent.safety.validator import ActionValidator
from deskagent.schemas import (
    Action,
    ActionResult,
    Feedback,
    ModelResponse,
    Observation,
    TaskState,
)
from deskagent.schemas.action import Point
from deskagent.schemas.observation import LogicalBounds
from deskagent.schemas.task import StepRecord, TokenUsage
from tests.fixtures.desktop_window.host import WindowHost


def task(**changes: object) -> TaskState:
    """Create a new synthetic user request, independent of the harness."""
    return TaskState.model_validate(
        dict(
            task_id="demo",
            instruction="Select both tiles",
            success_condition="both lit",
        )
        | changes
    )


def frame(number: int) -> Observation:
    """Each capture has its own identity and immutable image handle."""
    return Observation(
        frame_id=f"frame-{number}",
        image_ref=f"image-{number}",
        display_id="display",
        pixel_width=64,
        pixel_height=64,
        logical_width=64,
        logical_height=64,
        origin_x=0,
        origin_y=0,
        captured_at=100,
        capture_ms=1,
        active_app="fixture",
        window_id="tiles",
        window_bounds=LogicalBounds(x=0, y=0, width=64, height=64),
    )


def candidate(kind: str, before: Observation) -> Action:
    """Generate internal requests only, without extending vendor syntax."""
    parameters = {
        "ask_user": {"reason": "choose a tile"},
        "finish": {"result": "both lit"},
        "type": {"text": "synthetic input"},
        "wait": {"seconds": 1},
    }
    data = dict(
        action_id=f"a-{before.frame_id}",
        frame_id=before.frame_id,
        target="tile",
        expected_effect="lit",
        action=kind,
    )
    if kind == "click":
        return Action.model_validate(
            dict(data, parameters={"x": 32, "y": 32}, coordinate_space="model_pixels")
        )
    return Action.model_validate(dict(data, parameters=parameters[kind]))


class Replay:
    """Probe the order of callbacks, reservation boundaries and fake deliveries."""

    def __init__(self, *requests: str) -> None:
        self.requests = iter(requests)
        self.events: list[str] = []
        self.frames: list[Observation] = []
        self.predictions: list[TaskState] = []
        self.deliveries: list[Action] = []
        self.states: list[TaskState] = []
        self.deltas: list[tuple[TokenUsage | None, ...]] = []
        self.ledger: tuple[TokenUsage | None, ...] = ()
        self.stopped: Callable[[], bool] = lambda: True
        self.decision: Literal["ALLOW", "CONFIRM", "DENY"] = "ALLOW"
        self.allowed = True
        self.pause = self.cancel = self.held = False
        self.now = 100.0
        self.source: Observation | None = None
        # Two synthetic pixel samples resolved independently of the decision.
        self.tiles = {
            "image-1": (0, 0),
            "image-2": (255, 0),
            "image-3": (255, 0),
            "image-4": (255, 255),
        }
        self.result: Literal["EXECUTED", "BLOCKED", "FAILED", "UNCERTAIN"] = "EXECUTED"
        self.loop = ReactLoop(
            advance=self.advance,
            perception=self,
            current=lambda: self.source,
            session=self.session,
            model=self,
            policy=self,
            executor=self,
            validator=ActionValidator(),
            verifier=VisualVerifier(
                goal=lambda task, after: True
                if self.tiles[after.image_ref] == (255, 255)
                else None,
                effect=lambda action, before, after: self.tiles[before.image_ref][0]
                == 0
                and self.tiles[after.image_ref][0] == 255,
            ),
            attempt_history=lambda: self.ledger,
            execution_enabled=True,
            wall_time=lambda: self.now,
            clock=lambda: self.now,
        )

    @contextmanager
    def session(self, stopped: Callable[[], bool]) -> Iterator[None]:
        """Invalidate the grant before publishing any pause or wait."""
        assert not self.held and not stopped()
        self.stopped = stopped
        self.held = True
        self.events.append("enter")
        try:
            yield
        finally:
            self.stopped = lambda: True
            self.source = None
            self.held = False
            self.events.append("release")

    def observe(self) -> Observation:
        """Consume a capture only when the loop calls the perception port."""
        assert self.held
        self.events.append("observe")
        self.source = frame(len(self.frames) + 1)
        self.frames.append(self.source)
        return self.source

    def allow_model_request(self, task: TaskState, observation: Observation) -> bool:
        """Supply a per-request upload decision."""
        self.events.append("allow")
        return self.allowed

    def predict_action(
        self, task: TaskState, observation: Observation
    ) -> ModelResponse:
        """Bind one local action, or return a classified error."""
        assert self.held and self.source is observation
        self.predictions.append(task)
        self.events.append("predict")
        kind = next(self.requests)
        return ModelResponse(
            task_id=task.task_id,
            frame_id=observation.frame_id,
            request_id="local",
            model_id="replay",
            latency_ms=1,
            action=None if kind == "error" else candidate(kind, observation),
            error="invalid_action" if kind == "error" else None,
        )

    def locate_element(self, observation: Observation, target: str) -> Point | None:
        """Fail if the loop starts an independent grounding request."""
        raise AssertionError("unexpected location request")

    def review(
        self, task: TaskState, action: Action, observation: Observation
    ) -> Literal["ALLOW", "CONFIRM", "DENY"]:
        """Review each candidate under the current reservation."""
        self.events.append("review")
        return self.decision

    def execute(
        self, action: Action, observation: Observation, *, dry_run: bool = True
    ) -> ActionResult:
        """Delegate previews to P1 and count only simulated dispatches."""
        assert self.held and self.source is observation
        if dry_run:
            self.events.append("preview")
            return ControlledExecutor().execute(action, observation, dry_run=True)
        self.events.append("execute")
        self.deliveries.append(action)
        return ActionResult(
            action_id=action.root.action_id,
            frame_id=observation.frame_id,
            status=self.result,
            execute_ms=2,
            error=None if self.result == "EXECUTED" else "backend_failure",
        )

    def advance(
        self,
        state: TaskState,
        *,
        status: str,
        step: StepRecord | None = None,
        attempts: tuple[TokenUsage | None, ...] = (),
        error: str | None = None,
    ) -> TaskState:
        """Collect the exact delta at the STATE seam, without implementing its FSM."""
        assert not self.held
        self.deltas.append(attempts)
        return TaskState.model_validate(
            state.model_dump()
            | dict(
                status=status,
                current_step=state.current_step + int(step is not None),
                action_history=state.action_history + ((step,) if step else ()),
                errors=state.errors + ((error,) if error else ()),
                api_calls=state.api_calls + len(attempts),
            )
        )

    def run(
        self, state: TaskState | None = None, *, dry_run: bool = False
    ) -> TaskState:
        """Run or resume the same bound task."""
        return self.loop.run_task(
            state or task(),
            dry_run=dry_run,
            cancelled=lambda: self.cancel,
            pause_requested=lambda: self.pause,
            on_state=self.states.append,
        )


def _receipt(step: StepRecord) -> ActionResult:
    assert step.result is not None
    return step.result


def _evidence(step: StepRecord) -> Feedback:
    assert step.feedback is not None
    return step.feedback


def test_two_rounds_use_fresh_evidence_and_one_delivery_each():
    replay = Replay("click", "wait")
    state = replay.run()
    assert (
        state.status == "SUCCESS" and state.current_step == 2 and state.api_calls == 0
    )
    assert [s.status for s in replay.states] == ["RUNNING", "RUNNING", "SUCCESS"]
    assert (
        replay.events
        == [
            "enter",
            "observe",
            "allow",
            "predict",
            "review",
            "execute",
            "observe",
            "release",
        ]
        * 2
    )
    assert [a.root.frame_id for a in replay.deliveries] == ["frame-1", "frame-3"]
    assert len(replay.predictions[1].action_history) == 1
    assert [
        (f.scope, f.verdict, f.after_frame_id)
        for f in map(_evidence, state.action_history)
    ] == [("action", "PASS", "frame-2"), ("task", "PASS", "frame-4")]


def test_first_preview_only():
    replay = Replay("click", "click")
    state = replay.loop.run_task(
        task(),
        cancelled=lambda: False,
        pause_requested=lambda: False,
        on_state=replay.states.append,
    )
    assert state.status == "PAUSED" and state.current_step == 1
    (step,) = state.action_history
    assert _receipt(step).status == "DRY_RUN" and step.feedback is None
    assert len(replay.frames) == len(replay.predictions) == 1 and not replay.deliveries
    assert replay.source is None and replay.events[-2:] == ["preview", "release"]


@pytest.mark.parametrize("kind", ["ask_user", "finish"])
def test_controls_never_generate_receipts(kind):
    replay = Replay(kind)
    state = replay.run()
    (step,) = state.action_history
    assert not replay.deliveries and step.result is None and replay.source is None
    if kind == "finish":
        assert state.status == "PAUSED" and _evidence(step).verdict == "UNKNOWN"
        assert _evidence(step).scope == "task" and len(replay.frames) == 2
    else:
        assert state.status == "WAITING_FOR_USER" and len(replay.frames) == 1
        assert step.feedback is None


def test_finish_needs_independent_goal():
    replay = Replay("finish")
    replay.loop.verifier = VisualVerifier(goal=lambda t, f: f.image_ref == "image-2")
    state = replay.run()
    assert state.status == "SUCCESS" and state.action_history[-1].result is None
    assert not replay.deliveries


@pytest.mark.parametrize("kind", ["ask_user", "click"])
def test_resume_after_wait_discards_old_authority(kind):
    replay = Replay(kind, "click")
    replay.decision = "CONFIRM"
    waiting = replay.run()
    assert waiting.status == "WAITING_FOR_USER" and waiting.current_step == 1
    assert waiting.action_history[-1].result is None and not replay.deliveries
    assert replay.source is None and not replay.held
    replay.decision = "ALLOW"
    resumed = replay.run(waiting, dry_run=True)
    assert resumed.status == "PAUSED" and resumed.current_step == 2
    assert len(replay.predictions) == 2 and not replay.predictions[-1].action_history
    assert resumed.action_history[-1].action.root.frame_id == "frame-2"
    assert _receipt(resumed.action_history[-1]).status == "DRY_RUN"


def test_window_changes_during_review_require_new_decision(monkeypatch):
    replay = Replay("click", "click")
    original = replay.review

    def moved(state, action, before):
        replay.source = before.model_copy(update={"window_id": "different"})
        return original(state, action, before)

    monkeypatch.setattr(replay, "review", moved)
    paused = replay.run()
    assert paused.status == "PAUSED" and paused.errors == ("context_changed",)
    assert not replay.deliveries and replay.source is None
    monkeypatch.setattr(replay, "review", original)
    resumed = replay.run(paused, dry_run=True)
    assert resumed.action_history[-1].action.root.frame_id == "frame-2"
    assert len(replay.predictions) == 2 and replay.events.count("review") == 2


def test_pause_after_prediction_rejects_replayed_action(monkeypatch):
    replay = Replay("click")
    predict = replay.predict_action
    saved: list[ModelResponse] = []

    def interrupted(state, before):
        if not saved:
            saved.append(predict(state, before))
            replay.pause = True
        return saved[0]

    monkeypatch.setattr(replay, "predict_action", interrupted)
    paused = replay.run()
    assert paused.status == "PAUSED" and replay.source is None
    assert not replay.deliveries
    replay.pause = False
    resumed = replay.run(paused)
    assert resumed.status == "FAILED" and resumed.errors == ("response_mismatch",)
    assert not replay.deliveries and len(replay.frames) == 2


@pytest.mark.parametrize(
    "point", ["start", "observe", "predict_action", "review", "execute"]
)
def test_cancel_before_next_boundary(monkeypatch, point):
    replay = Replay("click", "click")
    if point == "start":
        replay.cancel = True
    else:
        original = getattr(replay, point)

        def cancel(*args, **kwargs):
            answer = original(*args, **kwargs)
            replay.cancel = True
            return answer

        monkeypatch.setattr(replay, point, cancel)
    state = replay.run()
    assert state.status == "CANCELLED" and replay.source is None
    assert replay.run(state) == state
    assert len(replay.predictions) == int(point not in ("start", "observe"))
    assert len(replay.deliveries) == int(point == "execute")
    if point == "execute":
        assert _receipt(state.action_history[-1]).status == "EXECUTED"
        assert len(replay.frames) == 1


def test_action_pass_exhausts_steps_without_claiming_success():
    replay = Replay("wait", "click")
    state = replay.run(task(max_steps=1))
    assert state.status == "FAILED" and state.errors == ("step_limit",)
    assert len(replay.predictions) == len(replay.deliveries) == state.current_step == 1
    assert _evidence(state.action_history[-1]).scope == "action"


def test_resume_does_not_restart_timeout_or_budget():
    replay = Replay("ask_user", "click")
    waiting = replay.run(task(api_calls=2))
    replay.now += 180
    state = replay.run(waiting)
    assert state.status == "FAILED" and state.errors == ("timeout",)
    assert state.api_calls == 2 and len(replay.frames) == 1 and not replay.deliveries


@pytest.mark.parametrize(
    "delay,code", [(-1, "stale_frame"), (6, "stale_frame"), (180, "timeout")]
)
def test_slow_prediction_cannot_deliver(monkeypatch, delay, code):
    replay = Replay("click")
    predict = replay.predict_action

    def slow(state, before):
        if delay < 0:
            replay.loop.wall_time = lambda: replay.now + delay
        else:
            replay.now += delay
        return predict(state, before)

    monkeypatch.setattr(replay, "predict_action", slow)
    state = replay.run()
    assert state.errors == (code,) and not replay.deliveries and not replay.held


@pytest.mark.parametrize("issue", ["denied", "request", "disabled", "error"])
def test_refusals_before_delivery(issue):
    replay = Replay("error" if issue == "error" else "click")
    if issue == "disabled":
        replay.loop.execution_enabled = False
    elif issue == "request":
        replay.allowed = False
    elif issue == "denied":
        replay.decision = "DENY"
    state = replay.run()
    assert state.status == "FAILED" and not replay.deliveries and not replay.held
    assert len(replay.predictions) == int(issue in ("denied", "error"))
    assert state.current_step == int(issue == "denied") and state.api_calls == 0


@pytest.mark.parametrize(
    "issue", ["extra", "task", "point", "multiple", "unknown_error"]
)
def test_reject_untrusted_predictions(monkeypatch, issue):
    replay = Replay("click")
    predict = replay.predict_action

    def malformed(state, before):
        answer = predict(state, before)
        if issue == "multiple":
            return [answer, answer]
        if issue == "extra":
            return answer.model_copy(update={"error": "untrusted"})
        if issue == "unknown_error":
            return answer.model_copy(update={"action": None, "error": "untrusted"})
        if issue == "point":
            data = answer.model_dump()
            data["action"]["parameters"]["x"] = 64
            return ModelResponse.model_validate(data)
        return answer.model_copy(update={"task_id": "other"})

    monkeypatch.setattr(replay, "predict_action", malformed)
    state = replay.run()
    assert state.status == "FAILED" and not replay.deliveries
    assert "untrusted" not in state.model_dump_json() and not state.action_history


@pytest.mark.parametrize("status", ["BLOCKED", "FAILED", "UNCERTAIN"])
def test_no_replay_on_failure(status):
    replay = Replay("click", "click")
    replay.result = status
    failed = replay.run()
    assert (
        failed.status == "FAILED"
        and _receipt(failed.action_history[-1]).status == status
    )
    assert replay.run(failed) == failed and len(replay.deliveries) == 1
    assert len(replay.frames) == len(replay.predictions) == 1


@pytest.mark.parametrize("issue", ["mismatch", "exception", "interrupt", "pause"])
def test_lost_receipt_is_uncertain_even_on_interrupt(monkeypatch, issue):
    replay = Replay("click")
    execute = replay.execute

    def lost(*args, **kwargs):
        result = execute(*args, **kwargs)
        if issue == "exception":
            raise RuntimeError("opaque")
        if issue == "interrupt":
            raise KeyboardInterrupt
        replay.pause = issue == "pause"
        return result.model_copy(update={"frame_id": "other"})

    monkeypatch.setattr(replay, "execute", lost)
    state = replay.run()
    assert state.status == ("CANCELLED" if issue == "interrupt" else "FAILED")
    assert _receipt(state.action_history[-1]).status == "UNCERTAIN"
    assert len(replay.deliveries) == 1 and "opaque" not in state.model_dump_json()


@pytest.mark.parametrize("issue", ["wrong_id", "empty", "duplicate", "missing"])
def test_bad_follow_up_never_discards_the_delivery(monkeypatch, issue):
    replay = Replay("click")
    observe = replay.observe

    def after():
        if not replay.frames:
            return observe()
        return replay.source if issue == "duplicate" else None

    def verify(state, before, action, result, after):
        if issue == "empty":
            return None
        return Feedback(
            action_id=action.root.action_id,
            frame_id=before.frame_id,
            after_frame_id="unseen",
            scope="task",
            verdict="PASS",
            evidence="invalid",
            verify_ms=1,
        )

    if issue in ("wrong_id", "empty"):
        monkeypatch.setattr(VisualVerifier, "verify", staticmethod(verify))
    else:
        monkeypatch.setattr(replay, "observe", after)
    state = replay.run()
    assert state.status in ("PAUSED", "FAILED") and not replay.held
    assert _receipt(state.action_history[-1]).status == "EXECUTED"
    assert _evidence(state.action_history[-1]).verdict == "UNKNOWN"
    assert len(replay.deliveries) == 1


@pytest.mark.parametrize("kind", ["finish", "click"])
def test_explicit_visual_contradiction_fails(kind):
    replay = Replay(kind)
    replay.loop.verifier = VisualVerifier(goal=lambda task, after: False)
    state = replay.run()
    assert (
        state.status == "FAILED"
        and _evidence(state.action_history[-1]).verdict == "FAIL"
    )


@pytest.mark.parametrize(
    "after", [None, frame(1), frame(2).model_copy(update={"captured_at": 99})]
)
def test_verifier_requires_fresh_capture(after):
    before = frame(1)
    verifier = VisualVerifier(goal=lambda t, f: True)
    feedback = verifier.verify(task(), before, candidate("finish", before), None, after)
    assert feedback.verdict == "UNKNOWN" and feedback.after_frame_id is None


def test_no_visual_predicate_means_unknown():
    replay = Replay("click")
    replay.loop.verifier = VisualVerifier()
    state = replay.run()
    assert state.status == "PAUSED"
    assert _evidence(state.action_history[-1]).verdict == "UNKNOWN"


def bind_gateway(replay: Replay, mode: str) -> RequestBudget:
    """Use the P2 gateway, parser and real reservation logic with a local transport."""
    fixtures = Path(__file__).parents[1] / "fixtures" / "api_smoke"
    png = base64.b64decode((fixtures / "blue_square.png.b64").read_bytes())
    budget = RequestBudget(
        max_attempts=0 if mode == "empty" else 2,
        limit_fen=2,
        input_token_bound=10_000,
        output_token_bound=1_000,
        input_fen_per_million=60,
        output_fen_per_million=400,
    )

    def grant():
        if replay.stopped() or replay.source is None:
            return None
        assert replay.source.window_bounds is not None
        return UploadGrant(
            observation=replay.source,
            region=replay.source.window_bounds,
            instruction=task().instruction,
            png_sha256=hashlib.sha256(png).hexdigest(),
            redacted=True,
        )

    def transport(route, body, *, timeout_s):
        replay.events.append("send")
        assert body["messages"][1]["content"][0]["text"] == task().instruction
        if mode == "cancel":
            replay.cancel = True
            raise TimeoutError
        if mode == "timeout" or (mode == "retry" and budget.attempts == 1):
            raise TimeoutError
        reply = json.loads((fixtures / "gui.json").read_text())
        if mode == "malformed":
            reply["choices"][0]["message"]["content"] *= 2
        return reply

    replay.loop.model = DoubaoGUIModel(
        enabled=True,
        model_id="fixture-only",
        budget=budget,
        current_grant=grant,
        resolve_image=lambda ref: png,
        transport=transport,
        system_prompt="fixture-only click",
        parse_action=parse_action,
        max_retries=1,
    )
    replay.loop.attempt_history = lambda: tuple(a.usage for a in budget.history)
    return budget


@pytest.mark.parametrize(
    "mode,calls,error",
    [
        ("retry", 2, None),
        ("timeout", 2, "timeout"),
        ("empty", 0, "budget_exhausted"),
        ("cancel", 1, None),
        ("malformed", 1, "invalid_action"),
    ],
)
def test_gateway_dispatch_deltas_and_retry_cancellation(mode, calls, error):
    replay = Replay()
    ledger = bind_gateway(replay, mode)
    state = replay.run(dry_run=True)
    assert state.api_calls == calls == ledger.attempts == replay.events.count("send")
    assert replay.deltas[-1] == tuple(a.usage for a in ledger.history)
    assert state.errors == ((error,) if error else ())
    assert not replay.deliveries and replay.stopped()
    if mode == "retry":
        assert replay.deltas[-1] == (
            None,
            TokenUsage(
                input_tokens=1300,
                output_tokens=50,
                cached_tokens=0,
                reasoning_tokens=10,
            ),
        )
        assert state.status == "PAUSED" and state.action_history[-1].retry_count == 1
        assert _receipt(state.action_history[-1]).status == "DRY_RUN"
        resumed = replay.run(state, dry_run=True)
        assert resumed.errors == ("budget_exhausted",) and resumed.api_calls == 2
        assert resumed.current_step == 1 and replay.deltas[-1] == ()
    else:
        assert state.status == ("CANCELLED" if mode == "cancel" else "FAILED")
        assert state.current_step == 0 and not state.action_history


def test_exception_after_dispatch_retains_unknown_attempt(monkeypatch):
    replay = Replay()

    def interrupted(state, before):
        replay.ledger += (None,)
        raise TimeoutError("untrusted")

    monkeypatch.setattr(replay, "predict_action", interrupted)
    state = replay.run()
    assert state.status == "FAILED" and state.errors == ("timeout",)
    assert replay.deltas[-1] == (None,) and state.api_calls == 1
    assert not state.action_history and not replay.deliveries


def test_context_omits_sensitive_history_and_non_visual_metadata():
    replay = Replay("type", "click")
    state = replay.run(task(active_app="untrusted", errors=("untrusted",)))
    context = replay.predictions[-1]
    assert "untrusted" not in context.model_dump_json()
    sent = context.action_history[0].action.root
    original = state.action_history[0].action.root
    assert sent.action == original.action == "type"
    assert sent.parameters.text == "[redacted]"
    assert original.parameters.text == "synthetic input"


@pytest.mark.skipif(
    find_spec("agentscope") is None, reason="requires isolated AgentScope SDK"
)
def test_agentscope_context_has_no_delivery_path(monkeypatch):
    # Use the installed SDK for all decisions. Inspect actual context instances
    # without substituting any message, state or lifecycle implementation.
    AgentState = import_module("agentscope.state").AgentState

    states = {}
    read_reply = AgentState.get_reply_message

    def inspect_reply(self, *args, **kwargs):
        states[id(self)] = self
        return read_reply(self, *args, **kwargs)

    monkeypatch.setattr(AgentState, "get_reply_message", inspect_reply)
    cases: list[tuple[Literal["ALLOW", "DENY", "CONFIRM"], int, str]] = [
        ("ALLOW", 1, "SUCCESS"),
        ("DENY", 0, "FAILED"),
        ("CONFIRM", 0, "WAITING_FOR_USER"),
    ]
    for decision, count, status in cases:
        replay = Replay("click")
        replay.tiles["image-2"] = (255, 255)
        replay.decision = decision
        replay.loop.context = agentscope_context
        result = replay.run(task(max_steps=1))
        assert result.status == status and len(replay.deliveries) == count
        assert replay.events.count("execute") == count
        assert len(replay.predictions) == 1
    replay = Replay("type", "click")
    replay.loop.context = agentscope_context
    assert replay.run().status == "SUCCESS"
    assert len(replay.deliveries) == 2
    assert len(replay.predictions[-1].action_history) == 1
    assert len(states) == 5
    for state in states.values():
        assert state.tool_context.activated_groups == []
        assert not state.has_awaiting_tool_calls()
        assert not state.get_unfinished_tool_calls("loop")
        assert "synthetic input" not in state.model_dump_json()
        assert all(
            block.type == "text" for msg in state.context for block in msg.content
        )


def test_p1_in_memory_window_holds_original_frame_through_pixel_check(tmp_path):
    host = WindowHost(tmp_path / "locks" / "desktop.lock")

    class WindowReplay(Replay):
        @contextmanager
        def session(self, stopped):
            with super().session(stopped), host.reserve() as window:
                self.window = window
                self.loop.current = window.current
                self.loop.executor = window.executor
                yield

        def observe(self):
            self.source = self.window.observe()
            return self.source

        def review(self, task, action, observation):
            assert self.window.accepts(observation)
            self.window.approve(action, observation)
            return "ALLOW"

        def goal(self, task, after):
            assert self.window.held and self.window.accepts(after)
            with Image.open(BytesIO(self.window.resolve(after.image_ref))) as image:
                return image.getpixel((60, 28)) == (27, 128, 79)

    replay = WindowReplay("click")
    replay.loop.wall_time = host.clock.wall_time
    replay.loop.verifier = VisualVerifier(goal=replay.goal)
    state = replay.run(task(instruction="Select tile", success_condition="tile green"))
    assert state.status == "SUCCESS" and host.surface.hits == 1
    assert _receipt(state.action_history[-1]).status == "EXECUTED"
    assert not replay.window.held


def test_expired_probe_and_reused_frame_stay_invalid_on_resume(monkeypatch):
    replay = Replay("ask_user", "click")
    probes = []
    acquire = replay.session

    @contextmanager
    def session(stopped):
        probes.append(stopped)
        with acquire(stopped):
            yield

    replay.loop.session = session
    waiting = replay.run()
    assert probes[0]() and not replay.held

    def stale():
        assert probes[0]() and not probes[1]()
        replay.source = frame(1)
        return replay.source

    monkeypatch.setattr(replay, "observe", stale)
    state = replay.run(waiting)
    assert state.status == "PAUSED" and state.errors == ("stale_frame",)
    assert len(replay.predictions) == 1 and not replay.deliveries


@pytest.mark.parametrize(
    "error,status",
    [
        ("context_changed", "PAUSED"),
        ("confirmation_required", "WAITING_FOR_USER"),
        ("cancelled", "CANCELLED"),
    ],
)
def test_executor_preflight_stop_never_requests_another_decision(
    monkeypatch, error, status
):
    replay = Replay("click")

    def refused(action, before, *, dry_run):
        return ActionResult(
            action_id=action.root.action_id,
            frame_id=before.frame_id,
            status="BLOCKED",
            error=error,
            execute_ms=0,
        )

    monkeypatch.setattr(replay, "execute", refused)
    state = replay.run()
    assert state.status == status and len(replay.predictions) == 1
    assert not replay.deliveries and not replay.held and len(replay.frames) == 1


@pytest.mark.parametrize(
    "stop,status,error",
    [
        ("pause", "PAUSED", "interrupted"),
        ("timeout", "FAILED", "timeout"),
        ("cancel", "CANCELLED", "cancelled"),
    ],
)
def test_stop_during_final_draft_check(monkeypatch, stop, status, error):
    host = TaskReplay(TASKS["T04"])
    execute = host.execute
    raster = host.surface.raster
    stopped = False

    def interrupt():
        nonlocal stopped
        pixels = raster()
        stopped = True
        return pixels

    def dispatch(action, frame, **kwargs):
        if action.root.action == "type":
            patch.setattr(host.surface, "raster", interrupt)
        return execute(action, frame, **kwargs)

    host.loop.clock = (
        lambda: host.spec.timeout_s if stopped and stop == "timeout" else 0
    )
    with monkeypatch.context() as patch:
        patch.setattr(host, "execute", dispatch)
        state = host.run(
            cancelled=lambda: stopped and stop == "cancel",
            pause_requested=lambda: stopped and stop == "pause",
        )
    blocked = state.action_history[-1]
    assert _receipt(blocked).status == "BLOCKED" and _receipt(blocked).error == error
    assert state.status == status and state.errors == (error,)
    assert host.stopped() and host.current is None and not host.images
    assert state.api_calls == 0
    assert host.inputs == 2 and host.model.predictions == state.current_step == 3
    assert isinstance(host.surface.facts, Chat) and host.surface.facts.draft is None
    if stop == "pause":
        resumed = host.run(state)
        fresh = resumed.action_history[-1].action.root
        assert resumed.status == "SUCCESS" and fresh.action == "type"
        assert fresh.frame_id != blocked.action.root.frame_id
        assert fresh.action_id != blocked.action.root.action_id
        assert host.inputs == 3 and host.model.predictions == resumed.current_step == 4
        assert host.surface.facts.draft == MESSAGE and not host.surface.facts.sent


@pytest.mark.parametrize(
    "status,error,pause,expected",
    [
        ("BLOCKED", "interrupted", False, "execution_blocked"),
        ("BLOCKED", "permission_denied", True, "execution_blocked"),
        ("BLOCKED", "timeout", True, "timeout"),
        ("FAILED", "interrupted", True, "execution_failed"),
        ("FAILED", "timeout", True, "execution_failed"),
        ("UNCERTAIN", "interrupted", True, "uncertain_execution"),
    ],
)
def test_receipt_priority_at_pause_boundary(
    monkeypatch, status, error, pause, expected
):
    replay = Replay("click")

    def refuse(action, before, *, dry_run):
        replay.pause = pause
        return ActionResult(
            action_id=action.root.action_id,
            frame_id=before.frame_id,
            status=status,
            error=error,
            execute_ms=0,
        )

    monkeypatch.setattr(replay, "execute", refuse)
    state = replay.run()
    assert state.status == "FAILED" and state.errors == (expected,)
    assert _receipt(state.action_history[-1]).status == status
    assert replay.run(state) == state and len(replay.predictions) == 1


def test_receipt_priority_at_pause_boundary_after_delivery(monkeypatch):
    replay = Replay("click")
    execute = replay.execute

    def pause_after_delivery(action, before, *, dry_run):
        receipt = execute(action, before, dry_run=dry_run)
        replay.pause = True
        return receipt

    monkeypatch.setattr(replay, "execute", pause_after_delivery)
    state = replay.run()
    (step,) = state.action_history
    assert state.status == "PAUSED" and _receipt(step).status == "EXECUTED"
    assert _evidence(step).verdict == "UNKNOWN"
    assert len(replay.deliveries) == len(replay.frames) == 1


def test_resume_blocked_for_uncertain_input_even_with_a_new_runner():
    first = Replay("click")
    first.result = "UNCERTAIN"
    failed = first.run()
    paused = TaskState.model_validate(failed.model_dump() | {"status": "PAUSED"})
    second = Replay("click")
    assert second.run(paused).status == "FAILED"
    assert [state.status for state in second.states] == ["FAILED"]
    assert not second.events


@pytest.mark.parametrize("change", ["missing_window", "lost_focus"])
def test_missing_or_changed_focus_cannot_yield_task_pass(monkeypatch, change):
    replay = Replay("click")
    observe = replay.observe

    def capture():
        source = observe()
        if change == "missing_window" or len(replay.frames) > 1:
            replay.source = source.model_copy(
                update={
                    "window_id": None if change == "missing_window" else "different",
                }
            )
        return replay.source

    replay.loop.verifier = VisualVerifier(goal=lambda t, f: True)
    monkeypatch.setattr(replay, "observe", capture)
    state = replay.run()
    assert state.status == "PAUSED" and not replay.held
    assert len(replay.deliveries) == int(change == "lost_focus")


def test_action_only_pass_cannot_validate_finish(monkeypatch):
    replay = Replay("finish")

    def effect_only(state, before, action, result, after):
        return Feedback(
            action_id=action.root.action_id,
            frame_id=before.frame_id,
            after_frame_id=after.frame_id,
            scope="action",
            verdict="PASS",
            evidence="action_only",
            verify_ms=1,
        )

    monkeypatch.setattr(VisualVerifier, "verify", staticmethod(effect_only))
    assert replay.run().status == "PAUSED" and not replay.deliveries


@pytest.mark.parametrize("kind", ["click", "ask_user"])
@pytest.mark.parametrize("stop", ["step_limit", "timeout", "cancelled"])
def test_resume_settles_before_running(kind, stop):
    replay = Replay(kind)
    old = replay.run(task(max_steps=1), dry_run=True)
    assert old.status == ("PAUSED" if kind == "click" else "WAITING_FOR_USER")
    replay.states.clear()
    replay.events.clear()
    replay.cancel = stop == "cancelled"
    if stop == "timeout":
        replay.now += 180
    final = replay.run(old)
    assert replay.states == [final]
    assert final.status == ("CANCELLED" if replay.cancel else "FAILED")
    if not replay.cancel:
        assert final.errors[-1] == stop
    assert final.action_history == old.action_history and not replay.events


@pytest.mark.parametrize("issue", ["lost", "expired", "paused"])
def test_stale_ask_user_settles_attempt_without_issuing_step(monkeypatch, issue):
    replay = Replay("ask_user")
    predict = replay.predict_action

    def predict_once(state, before):
        replay.ledger += (None,)
        answer = predict(state, before)
        if issue == "expired":
            replay.now += 7
        elif issue == "lost":
            replay.source = None
        return answer

    def validate(action, before):
        ActionValidator().validate(action, before)
        replay.pause = issue == "paused"

    monkeypatch.setattr(replay, "predict_action", predict_once)
    monkeypatch.setattr(replay.loop.validator, "validate", validate)
    paused = replay.run()
    assert paused.status == "PAUSED" and paused.api_calls == 1
    assert not paused.action_history and paused.current_step == 0
    assert replay.deltas[-1] == (None,) and not replay.held and not replay.deliveries


@pytest.mark.parametrize("stage", ["predict", "verify"])
@pytest.mark.parametrize("fault", [TypeError, ArithmeticError, KeyboardInterrupt])
def test_adapter_fault_settles_dispatch_and_receipt(monkeypatch, stage, fault):
    replay = Replay("click")
    predict = replay.predict_action

    def predict_once(state, before):
        replay.ledger += (None, TokenUsage(input_tokens=8))
        if stage == "predict":
            raise fault("private")
        return predict(state, before)

    def unavailable(state, after):
        raise fault("private")

    monkeypatch.setattr(replay, "predict_action", predict_once)
    replay.loop.verifier = VisualVerifier(goal=unavailable)
    state = replay.run()
    assert state.status == ("CANCELLED" if fault is KeyboardInterrupt else "FAILED")
    if fault is not KeyboardInterrupt:
        assert state.errors
    assert replay.states[-1] == state and "private" not in state.model_dump_json()
    assert state.api_calls == 2 and replay.deltas[-1] == replay.ledger
    assert not replay.held and replay.run(state) == state
    assert state.current_step == len(replay.deliveries) == int(stage == "verify")
    if stage == "verify":
        (step,) = state.action_history
        assert _receipt(step).status == "EXECUTED"
        assert _evidence(step).verdict == "UNKNOWN"


@pytest.mark.parametrize("threaded", [False, True])
def test_running_callback_cannot_reenter_or_exceed_steps(threaded):
    replay = Replay("click", "wait", "click")
    observed = []

    def notify(state):
        observed.append(state.status)
        if state.status == "RUNNING" and state.current_step == 1:
            with pytest.raises(RuntimeError, match="task_already_running"):
                if threaded:
                    pool.submit(replay.run, state).result(timeout=2)
                else:
                    replay.run(state)

    with ThreadPoolExecutor(max_workers=1) as pool:
        final = replay.loop.run_task(
            task(max_steps=2),
            dry_run=False,
            cancelled=lambda: False,
            pause_requested=lambda: False,
            on_state=notify,
        )
    assert final.status == "SUCCESS" and replay.run(final) == final
    assert observed == ["RUNNING", "RUNNING", "SUCCESS"]
    assert len(replay.deliveries) == len(replay.predictions) == 2


def test_report_error_propagates_and_releases_runner():
    replay = Replay("click")
    snapshots = []

    def report(state):
        snapshots.append(state)
        if state.current_step:
            raise RuntimeError("report_failed")

    with pytest.raises(RuntimeError, match="report_failed"):
        replay.loop.run_task(
            task(),
            cancelled=lambda: False,
            pause_requested=lambda: False,
            on_state=report,
        )
    assert not replay.held and snapshots[-1].status == "PAUSED"
    replay.cancel = True
    assert replay.run(snapshots[-1]).status == "CANCELLED"


@pytest.mark.parametrize("delay", [3.0, 0.000001])
def test_new_id_from_before_dispatch_is_not_evidence(monkeypatch, delay):
    replay = Replay("click")
    predict = replay.predict_action

    def delayed(state, before):
        replay.now += delay
        return predict(state, before)

    monkeypatch.setattr(replay, "predict_action", delayed)
    replay.loop.verifier = VisualVerifier(goal=lambda t, f: True)
    state = replay.run()
    assert state.status == "PAUSED" and state.errors[-1] == "stale_frame"
    assert len(replay.deliveries) == state.current_step == 1
    (step,) = state.action_history
    assert _receipt(step).status == "EXECUTED"
    assert _evidence(step).verdict == "UNKNOWN"
    assert _evidence(step).after_frame_id is None


@pytest.mark.parametrize("kind", ["click", "ask_user"])
def test_resume_keeps_snapshot_while_pause_is_still_requested(kind):
    replay = Replay(kind)
    old = replay.run(dry_run=True)
    replay.pause = True
    replay.states.clear()
    replay.events.clear()
    assert replay.run(old) == old
    assert not replay.states and not replay.events


def test_fresh_follow_up_uses_wall_time_and_accepts_same_clock_tick(monkeypatch):
    replay = Replay("click")
    replay.loop.clock = lambda: replay.now + 500
    predict = replay.predict_action
    observe = replay.observe

    def delayed(state, before):
        replay.now += 3.25
        return predict(state, before)

    def fresh():
        replay.source = observe().model_copy(update={"captured_at": replay.now})
        return replay.source

    monkeypatch.setattr(replay, "predict_action", delayed)
    monkeypatch.setattr(replay, "observe", fresh)
    replay.tiles["image-2"] = (255, 255)
    assert replay.run().status == "SUCCESS"
