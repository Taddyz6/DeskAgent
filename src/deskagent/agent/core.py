"""One visual decision and at most one executor call per desktop reservation."""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from math import isfinite
from threading import Lock
from time import monotonic, time

from deskagent.agent.prompts import visual_context
from deskagent.ports import (
    ActionValidator,
    Executor,
    GUIModel,
    Perception,
    SafetyPolicy,
    Verifier,
)
from deskagent.schemas import (
    Action,
    ActionResult,
    Feedback,
    ModelResponse,
    Observation,
    TaskState,
)
from deskagent.schemas.task import StepRecord, TokenUsage

_MODEL_ERRORS = {
    "budget_exhausted",
    "connection_error",
    "disabled",
    "invalid_action",
    "invalid_request",
    "invalid_response",
    "not_authorized",
    "outside_region",
    "privacy_denied",
    "stale_frame",
    "timeout",
    "transport_error",
    "usage_exceeded",
}


class _Stop(Exception):
    """Unwind the reservation before publishing a state change."""

    def __init__(self, status: str, error: str | None = None) -> None:
        self.status = status
        self.error = error


@dataclass
class _Turn:
    """Keep partial evidence even when interrupted after a request or delivery."""

    action: Action | None = None
    result: ActionResult | None = None
    feedback: Feedback | None = None
    attempts: tuple[TokenUsage | None, ...] = ()

    def record(self, elapsed_s: float) -> StepRecord | None:
        if self.action is None:
            return None
        request = self.action.root
        if self.feedback is None and (
            request.action == "finish"
            or (self.result and self.result.status in ("EXECUTED", "UNCERTAIN"))
        ):
            self.feedback = Feedback(
                action_id=request.action_id,
                frame_id=request.frame_id,
                scope="task" if request.action == "finish" else "action",
                verdict="UNKNOWN",
                evidence="no_verified_follow_up",
                verify_ms=0,
            )
        return StepRecord(
            action=self.action,
            result=self.result,
            feedback=self.feedback,
            retry_count=max(0, len(self.attempts) - 1),
            elapsed_ms=elapsed_s * 1000,
        )


@dataclass(kw_only=True)
class ReactLoop:
    """Bind once per task and give the command layer the bound run_task method.

    The host's session takes a stop probe for gateway retries and input checks.
    It must revoke all grants and release the reservation on exit. current()
    samples the authorized source with current window/display facts, without
    capturing a replacement. attempt_history reads a serial, task-local ledger
    of dispatched attempts, or returns () for a purely local model.

    Optional terminal_verifier is a trusted, read-only host capability. Before
    dispatch, bind permission to the task, step, click, source and expected
    destination. Check the capture scope before observing and revoke upload and
    input grants on focus change. Only the host can attest window ownership,
    approval and conclusive visual evidence for this exact transition.
    """

    perception: Perception
    model: GUIModel
    validator: ActionValidator
    policy: SafetyPolicy
    executor: Executor
    verifier: Verifier
    advance: Callable[..., TaskState]
    session: Callable[[Callable[[], bool]], AbstractContextManager[object]]
    current: Callable[[], Observation | None]
    attempt_history: Callable[[], tuple[TokenUsage | None, ...]]
    context: Callable[[TaskState], TaskState] = visual_context
    terminal_verifier: Verifier | None = None
    execution_enabled: bool = False
    timeout_s: float = 180
    max_frame_age_s: float = 5
    clock: Callable[[], float] = monotonic
    wall_time: Callable[[], float] = time
    _deadline: float | None = field(default=None, init=False)
    _frames: set[str] = field(default_factory=set, init=False)
    _actions: set[str] = field(default_factory=set, init=False)
    _last: TaskState | None = field(default=None, init=False, repr=False)
    _run_lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        for limit in (self.timeout_s, self.max_frame_age_s):
            if not isfinite(limit) or limit <= 0:
                raise ValueError("invalid_time_limit")

    def run_task(
        self,
        task: TaskState,
        *,
        dry_run: bool = True,
        cancelled: Callable[[], bool],
        pause_requested: Callable[[], bool],
        on_state: Callable[[TaskState], None],
    ) -> TaskState:
        """Run or resume serially. Reject concurrent and recursive calls immediately."""
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("task_already_running")
        try:
            return self._run(task, dry_run, cancelled, pause_requested, on_state)
        finally:
            self._run_lock.release()

    def _run(
        self,
        task: TaskState,
        dry_run: bool,
        cancelled: Callable[[], bool],
        pause_requested: Callable[[], bool],
        on_state: Callable[[TaskState], None],
    ) -> TaskState:
        state = TaskState.model_validate(task.model_dump(warnings=False))
        if self._last is not None and state != self._last:
            raise ValueError("expected_current_snapshot")
        if state.status in ("CANCELLED", "FAILED", "SUCCESS"):
            return state
        if self._deadline is None:
            self._deadline = self.clock() + self.timeout_s
            for item in state.action_history:
                self._actions.add(item.action.root.action_id)
                self._frames.add(item.action.root.frame_id)
                if item.feedback and item.feedback.after_frame_id:
                    self._frames.add(item.feedback.after_frame_id)

        def check() -> None:
            if cancelled():
                raise _Stop("CANCELLED")
            if self._deadline is None or not self.clock() < self._deadline:
                raise _Stop("FAILED", "timeout")
            previous = state.action_history[-1].result if state.action_history else None
            if previous and previous.status == "UNCERTAIN":
                raise _Stop("FAILED", "uncertain_execution")
            if state.current_step >= state.max_steps:
                raise _Stop("FAILED", "step_limit")
            if pause_requested():
                raise _Stop("PAUSED")

        while True:
            started = self.clock()
            turn = _Turn()
            error = None
            try:
                check()
                if type(dry_run) is not bool or (
                    not dry_run and self.execution_enabled is not True
                ):
                    raise _Stop("FAILED", "execution_disabled")
                # STATE forbids entering RUNNING with an exhausted or uncertain
                # snapshot. Settle those cases directly from the suspended state.
                if state.status != "RUNNING":
                    status = "RUNNING"
                else:
                    with self._reservation(check):
                        status = self._round(state, turn, dry_run, check)
            except _Stop as stop:
                status, error = stop.status, stop.error
                if status == "PAUSED" and state.status in (
                    "PAUSED",
                    "WAITING_FOR_USER",
                ):
                    return state
            except KeyboardInterrupt:
                status = "CANCELLED"
            except TimeoutError:
                status, error = "FAILED", "timeout"
            except PermissionError:
                status, error = "FAILED", "permission_denied"
            except ImportError:
                status, error = "FAILED", "dependency_unavailable"
            except Exception:
                # Opaque adapters can fail after dispatch. Settle the evidence
                # below without exposing their diagnostics. STATE and reporting
                # run outside this boundary and must propagate their own errors.
                status, error = "FAILED", "adapter_error"

            if (
                turn.result
                and turn.result.status == "UNCERTAIN"
                and status != "CANCELLED"
            ):
                status, error = "FAILED", "uncertain_execution"
            step = turn.record(self.clock() - started)
            state = self.advance(
                state, status=status, step=step, attempts=turn.attempts, error=error
            )
            self._last = state
            on_state(state)
            if state.status != "RUNNING":
                return state

    @contextmanager
    def _reservation(self, check: Callable[[], None]) -> Iterator[None]:
        # A probe retained by an earlier gateway must stay revoked on resume.
        active = True

        def stopped() -> bool:
            if not active:
                return True
            try:
                check()
            except _Stop:
                return True
            return False

        try:
            with self.session(stopped):
                yield
        finally:
            active = False

    def _require_current(self, frame: Observation) -> None:
        if self.current() != frame:
            raise _Stop("PAUSED", "context_changed")
        if not 0 <= self.wall_time() - frame.captured_at <= self.max_frame_age_s:
            raise _Stop("PAUSED", "stale_frame")

    def _observe(self, check: Callable[[], None]) -> Observation:
        check()
        frame = self.perception.observe()
        if not isinstance(frame, Observation):
            raise _Stop("FAILED", "invalid_observation")
        # DesktopSession and InputPermissions pin the original object's identity.
        Observation.model_validate(frame.model_dump(warnings=False))
        if frame.frame_id in self._frames:
            raise _Stop("PAUSED", "stale_frame")
        self._frames.add(frame.frame_id)
        check()
        self._require_current(frame)
        return frame

    def _predict(
        self,
        state: TaskState,
        before: Observation,
        turn: _Turn,
        check: Callable[[], None],
    ) -> Action:
        check()
        prompt = self.context(state)
        if self.policy.allow_model_request(state, before) is not True:
            raise _Stop("FAILED", "request_denied")
        offset = len(self.attempt_history())
        self._require_current(before)
        check()
        try:
            raw = self.model.predict_action(prompt, before)
        except ConnectionError as exc:
            raise _Stop("FAILED", "connection_error") from exc
        finally:
            # The last response alone loses retries, timeouts and interrupted sends.
            turn.attempts = self.attempt_history()[offset:]

        check()
        if not isinstance(raw, ModelResponse):
            raise _Stop("FAILED", "invalid_response")
        try:
            response = ModelResponse.model_validate(raw.model_dump(warnings=False))
        except ValueError as exc:
            raise _Stop("FAILED", "invalid_response") from exc
        if response.task_id != state.task_id or response.frame_id != before.frame_id:
            raise _Stop("FAILED", "response_mismatch")
        action = response.action
        if action is None:
            code = response.error
            raise _Stop("FAILED", code if code in _MODEL_ERRORS else "model_error")
        if action.root.action_id in self._actions:
            raise _Stop("FAILED", "repeat_action")
        try:
            self.validator.validate(action, before)
        except ValueError as exc:
            raise _Stop("FAILED", "invalid_action") from exc
        self._require_current(before)
        check()
        self._actions.add(action.root.action_id)
        turn.action = action
        return action

    def _round(
        self, state: TaskState, turn: _Turn, dry_run: bool, check: Callable[[], None]
    ) -> str:
        before = self._observe(check)
        action = self._predict(state, before, turn, check)
        if action.root.action == "ask_user":
            return "WAITING_FOR_USER"
        terminal = None
        if action.root.action != "finish":
            if not dry_run and not (
                before.window_id and before.active_app and before.window_bounds
            ):
                raise _Stop("PAUSED", "missing_window")
            decision = self.policy.review(state, action, before)
            self._require_current(before)
            check()
            if decision == "CONFIRM":
                return "WAITING_FOR_USER"
            if decision != "ALLOW":
                raise _Stop("FAILED", "permission_denied")
            # A newly installed verifier cannot authorize an earlier dispatch.
            terminal = self.terminal_verifier
            self._execute(turn, action, before, dry_run)
            assert turn.result is not None
            self._check_receipt(turn.result, check)
            check()
            if dry_run:
                return "PAUSED"
        return self._verify(state, before, turn, check, terminal)

    @staticmethod
    def _check_receipt(result: ActionResult, check: Callable[[], None]) -> None:
        if result.error == "cancelled":
            raise _Stop("CANCELLED")
        if result.status == "UNCERTAIN":
            raise _Stop("FAILED", "uncertain_execution")
        if result.status == "BLOCKED":
            if result.error == "timeout":
                raise _Stop("FAILED", "timeout")
            if result.error == "interrupted":
                # Losing the reservation can also interrupt preflight. Only
                # the host's stop probe can establish a resumable pause.
                check()
            if result.error == "confirmation_required":
                raise _Stop("WAITING_FOR_USER")
            if result.error in {
                "stale_frame",
                "fresh_frame_required",
                "context_changed",
            }:
                raise _Stop("PAUSED", "context_changed")
            raise _Stop("FAILED", "execution_blocked")
        if result.status == "FAILED":
            raise _Stop("FAILED", "execution_failed")

    def _verify(
        self,
        state: TaskState,
        before: Observation,
        turn: _Turn,
        check: Callable[[], None],
        terminal: Verifier | None,
    ) -> str:
        action = turn.action
        assert action is not None
        # Compare Unix seconds from the same host clock, after execution has
        # returned. Two captures can legitimately share one clock tick.
        earliest_s = self.wall_time()
        after = self._observe(check)
        if after.captured_at < max(before.captured_at, earliest_s):
            raise _Stop("PAUSED", "stale_frame")
        if (
            before.active_app != after.active_app
            or before.display_id != after.display_id
        ):
            raise _Stop("PAUSED", "context_changed")
        switched = before.window_id != after.window_id
        check()
        verifier = self.verifier
        if switched:
            if (
                terminal is None
                or terminal is not self.terminal_verifier
                or action.root.action != "click"
                or turn.result is None
                or turn.result.status != "EXECUTED"
                or not after.window_id
                or not after.window_bounds
                or after.image_ref == before.image_ref
            ):
                raise _Stop("PAUSED", "context_changed")
            verifier = terminal
        feedback = verifier.verify(state, before, action, turn.result, after)
        if not isinstance(feedback, Feedback):
            raise _Stop("FAILED", "invalid_feedback")
        feedback = Feedback.model_validate(feedback.model_dump(warnings=False))
        if (
            feedback.action_id != action.root.action_id
            or feedback.frame_id != before.frame_id
            or feedback.after_frame_id not in (None, after.frame_id)
        ):
            raise _Stop("FAILED", "feedback_mismatch")
        if switched:
            check()
        self._require_current(after)
        check()
        # No action-level evidence can continue the loop on a new window.
        if switched and (
            terminal is not self.terminal_verifier
            or feedback.scope != "task"
            or feedback.verdict == "UNKNOWN"
        ):
            raise _Stop("PAUSED", "context_changed")
        turn.feedback = feedback
        if feedback.verdict == "FAIL":
            raise _Stop("FAILED", "verification_failed")
        if feedback.verdict == "UNKNOWN":
            return "PAUSED"
        if feedback.scope == "task":
            return "SUCCESS"
        if action.root.action == "finish":
            return "PAUSED"
        return "RUNNING"

    def _execute(
        self, turn: _Turn, action: Action, before: Observation, dry_run: bool
    ) -> None:
        started = self.clock()
        try:
            raw = self.executor.execute(action, before, dry_run=dry_run)
            if isinstance(raw, ActionResult):
                result = ActionResult.model_validate(raw.model_dump(warnings=False))
                if (
                    result.action_id == action.root.action_id
                    and result.frame_id == before.frame_id
                    and (
                        result.status in ("BLOCKED", "FAILED", "UNCERTAIN")
                        or (result.status == "DRY_RUN") == dry_run
                    )
                ):
                    turn.result = result
                    return
        except Exception:
            # Driver exceptions can contain data from the desktop.
            raise _Stop("FAILED", "uncertain_execution") from None
        finally:
            if turn.result is None:
                # Even Ctrl-C cannot rule out input once the port was entered.
                turn.result = ActionResult(
                    action_id=action.root.action_id,
                    frame_id=before.frame_id,
                    status="UNCERTAIN",
                    error="missing_receipt",
                    execute_ms=(self.clock() - started) * 1000,
                )
