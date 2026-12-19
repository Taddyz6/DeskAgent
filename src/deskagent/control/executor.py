"""Single-step, frame-bound desktop execution with an offline default."""

import math
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from threading import Event, Lock
from typing import Literal, Protocol

from deskagent.control.desktop_session import (
    DesktopSession,
    DesktopSessionBusyError,
    DesktopSessionError,
)
from deskagent.control.keyboard import (
    Clipboard,
    KeyboardDriver,
    MacClipboard,
    MacKeyboard,
    needs_clipboard,
    normalize_keys,
    run_keyboard,
)
from deskagent.control.mouse import (
    InputPreflightError,
    MacMouse,
    MouseDriver,
    _native_input_scope,
    run_mouse,
)
from deskagent.safety.permissions import ControlBlocked, InputPermissions
from deskagent.safety.validator import ActionValidator
from deskagent.schemas import Action, ActionResult, Observation

Status = Literal["DRY_RUN", "EXECUTED", "BLOCKED", "FAILED", "UNCERTAIN"]
PermissionProbe = Callable[[Action, Observation], InputPermissions]


class Clock(Protocol):
    """Local timing source. A wait returns true when the stop event is set."""

    def monotonic(self) -> float: ...
    def wall_time(self) -> float: ...
    def wait(self, cancelled: Event, seconds: float) -> bool: ...


class _SystemClock:
    monotonic = staticmethod(time.monotonic)
    wall_time = staticmethod(time.time)

    @staticmethod
    def wait(cancelled: Event, seconds: float) -> bool:
        return cancelled.wait(seconds)


@dataclass(frozen=True, slots=True)
class ActionPreview:
    """Displayable intent and integer desktop positions, with text contents omitted."""

    kind: str
    points: tuple[tuple[int, int], ...]


@dataclass(slots=True)
class _Delivery:
    """Track whether an event might already have reached the desktop."""

    attempted: bool = False

    def emit(
        self,
        check: Callable[[], object],
        on_first_effect: Callable[[], None],
        operation: Callable[[], None],
    ) -> None:
        check()
        previous = self.attempted
        self.attempted = True
        try:
            operation()
        except InputPreflightError as exc:
            self.attempted = previous
            raise ControlBlocked("driver_preflight") from exc
        finally:
            # A driver may still refuse during native preflight. Commit the
            # step once an input was sent or its delivery became uncertain.
            if not previous and self.attempted:
                on_first_effect()


def _prepare(action: Action, observation: Observation) -> tuple[Action, ActionPreview]:
    # model_copy(update=...) and model_construct() bypass Pydantic validation.
    action = Action.model_validate(action.model_dump(warnings=False))
    Observation.model_validate(observation.model_dump(warnings=False))
    request = action.root
    if request.action in ("ask_user", "finish"):
        raise ControlBlocked("orchestrator_request")
    if request.action == "hotkey":
        normalize_keys(request.parameters.keys)
    return action, ActionPreview(
        request.action, ActionValidator().points(action, observation)
    )


class ControlledExecutor:
    """Execute at most one action on an observed frame under the owner's lock.

    Reuse one executor per task for its cancellation latch, step budget and
    record of attempted action IDs. The caller acquires the session before
    observing, supplies a fresh local permission probe, and keeps the lock
    through subsequent observation and verification. Failure cleanup affects
    the reservation this executor owns. On reuse, ownership transfers at an
    admitted wait or when the first driver call may have delivered input.
    """

    def __init__(
        self,
        *,
        session: DesktopSession | None = None,
        permissions: PermissionProbe | None = None,
        mouse: MouseDriver | None = None,
        keyboard: KeyboardDriver | None = None,
        clipboard: Clipboard | None = None,
        clock: Clock | None = None,
        interval_s: float = 0.1,
        max_frame_age_s: float = 5,
        max_steps: int = 30,
    ) -> None:
        if not math.isfinite(interval_s) or interval_s < 0:
            raise ValueError("invalid_action_interval")
        if not math.isfinite(max_frame_age_s) or max_frame_age_s <= 0:
            raise ValueError("invalid_frame_age")
        if type(max_steps) is not int or max_steps <= 0:
            raise ValueError("invalid_step_limit")
        self._session = session if session is not None else DesktopSession()
        self._generation = self._session.generation
        self._permissions = permissions
        self._mouse = mouse if mouse is not None else MacMouse()
        self._keyboard = keyboard if keyboard is not None else MacKeyboard()
        self._clipboard = clipboard if clipboard is not None else MacClipboard()
        self._clock = clock if clock is not None else _SystemClock()
        self._interval_s = interval_s
        self._max_frame_age_s = max_frame_age_s
        self._max_steps = max_steps
        self._ids: set[str] = set()
        self._used_frames: set[str] = set()
        self._last_end: float | None = None
        self._cancelled = Event()
        self._state_lock = Lock()
        self._running = False

    def cancel(self) -> None:
        """Wake waits, stop new input and release this executor's reservation."""
        with self._state_lock:
            self._cancelled.set()
            generation = self._generation
        self._session.release_if_current(generation)

    @contextmanager
    def _live_guard(self, observation: Observation) -> Iterator[None]:
        with self._session.guard(observation):
            try:
                yield
            except BaseException:
                # Pinning another holder's frame for validation does not
                # authorize this executor to retire that holder's reservation.
                self._session.release_if_current(self._generation)
                raise

    def preview(self, action: Action, observation: Observation) -> ActionPreview:
        """Resolve offline intent and coordinates. Unsafe intents raise ValueError."""
        _, preview = _prepare(action, observation)
        return preview

    def _requires_user_lock(self, action: Action, clipboard_access: bool) -> bool:
        kind = action.root.action
        if kind == "wait":
            return False
        if kind in ("type", "hotkey"):
            return isinstance(self._keyboard, MacKeyboard) or (
                clipboard_access and isinstance(self._clipboard, MacClipboard)
            )
        return isinstance(self._mouse, MacMouse)

    def _check_live(
        self,
        action: Action,
        observation: Observation,
        *,
        clipboard_access: bool,
        scroll_target: tuple[int, int] | None = None,
        check_age: bool = True,
    ) -> InputPermissions:
        if self._cancelled.is_set():
            raise ControlBlocked("cancelled")
        if not self._session.accepts(observation):
            raise ControlBlocked("fresh_frame_required")
        if self._permissions is None:
            raise ControlBlocked("permission_denied")
        if not self._session.uses_user_lock and self._requires_user_lock(
            action, clipboard_access
        ):
            raise ControlBlocked("user_lock_required")
        permissions = self._permissions(action, observation)
        permissions.check(action, observation, needs_clipboard=clipboard_access)
        if scroll_target is not None and permissions.pointer != scroll_target:
            raise ControlBlocked("cursor_changed")
        age = self._clock.wall_time() - observation.captured_at
        if check_age and not 0 <= age <= self._max_frame_age_s:
            raise ControlBlocked("stale_frame")
        # A permission probe can coincide with user takeover or a new capture.
        if self._cancelled.is_set() or not self._session.accepts(observation):
            raise ControlBlocked("interrupted")
        return permissions

    def _wait(self, seconds: float, check: Callable[[], object]) -> None:
        deadline = self._clock.monotonic() + seconds
        while (remaining := deadline - self._clock.monotonic()) > 0:
            if self._clock.wait(self._cancelled, min(remaining, 0.05)):
                raise ControlBlocked("cancelled")
            check()

    def _dispatch(
        self,
        action: Action,
        observation: Observation,
        preview: ActionPreview,
        delivery: _Delivery,
    ) -> None:
        request = action.root
        if request.action_id in self._ids or request.frame_id in self._used_frames:
            raise ControlBlocked("repeat_action_or_frame")
        if len(self._ids) >= self._max_steps:
            raise ControlBlocked("step_limit")
        check = partial(
            self._check_live,
            action,
            observation,
            clipboard_access=needs_clipboard(action),
        )
        grant = check()
        if request.action == "scroll":
            # Every later sample, including native preflight, must authorize
            # the same point that the driver will put in the scroll event.
            check = partial(check, scroll_target=grant.pointer)
        if self._last_end is not None:
            delay = self._interval_s - (self._clock.monotonic() - self._last_end)
            self._wait(delay, check)

        check()
        self._ids.add(request.action_id)
        self._used_frames.add(request.frame_id)

        def claim_reservation() -> None:
            # The guard pins this acquisition until driver cleanup is done.
            # A wait can still be refused here. A possible input must be
            # accounted for even if a concurrent cancellation is pending.
            with self._state_lock:
                generation = self._session.generation
                cancelled = self._cancelled.is_set()
                if not delivery.attempted:
                    if cancelled:
                        raise ControlBlocked("cancelled")
                    if generation is None:
                        raise ControlBlocked("fresh_frame_required")
                self._generation = generation
            if cancelled:
                self._session.release_if_current(generation)

        emit = partial(delivery.emit, check, claim_reservation)
        with _native_input_scope(self._session, check):
            if request.action == "wait":
                claim_reservation()
                self._wait(request.parameters.seconds, partial(check, check_age=False))
            elif request.action in ("type", "hotkey"):
                run_keyboard(
                    action,
                    self._keyboard,
                    self._clipboard,
                    emit,
                    lambda seconds: self._wait(seconds, check),
                )
            else:
                points = preview.points
                if request.action == "scroll" and grant.pointer is not None:
                    points = (grant.pointer,)
                run_mouse(action, points, self._mouse, emit)
        if self._cancelled.is_set() or not self._session.accepts(observation):
            raise ControlBlocked("interrupted")

    def execute(
        self, action: Action, observation: Observation, *, dry_run: bool = True
    ) -> ActionResult:
        """Return an execution receipt. A dry run never probes or opens the desktop."""
        with self._state_lock:
            if self._running:
                return ActionResult(
                    action_id=action.root.action_id,
                    frame_id=action.root.frame_id,
                    status="BLOCKED",
                    error="executor_busy",
                    execute_ms=0,
                )
            self._running = True
        start = self._clock.monotonic()
        request = action.root
        status: Status = "BLOCKED"
        error: str | None = None
        delivery = _Delivery()
        try:
            if type(dry_run) is not bool:
                raise ControlBlocked("invalid_execution_mode")
            if self._cancelled.is_set():
                raise ControlBlocked("cancelled")
            with nullcontext() if dry_run else self._live_guard(observation):
                try:
                    action, preview = _prepare(action, observation)
                except ValueError as exc:
                    raise ControlBlocked("invalid_action") from exc
                if dry_run:
                    status = "DRY_RUN"
                else:
                    self._dispatch(action, observation, preview, delivery)
                    status = "EXECUTED"
        except ControlBlocked as exc:
            error = exc.reason
        except DesktopSessionBusyError:
            error = "executor_busy"
        except DesktopSessionError:
            error = "fresh_frame_required"
        except KeyboardInterrupt:
            self._cancelled.set()
            error = "cancelled"
        except Exception:
            # Injected host/driver failures are opaque and can contain user data.
            status, error = "FAILED", "backend_failure"
        finally:
            if delivery.attempted or status == "EXECUTED":
                self._last_end = self._clock.monotonic()
            with self._state_lock:
                self._running = False
        if error is not None and delivery.attempted:
            status = "UNCERTAIN"
        return ActionResult(
            action_id=request.action_id,
            frame_id=request.frame_id,
            status=status,
            error=error,
            execute_ms=(self._clock.monotonic() - start) * 1000,
        )
