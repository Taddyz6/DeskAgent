"""Mouse operations used by the guarded executor. All positions are desktop points."""

import os
import sys
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from functools import partial
from importlib import import_module
from threading import local
from types import ModuleType
from typing import Protocol

from deskagent.control.desktop_session import DesktopSession
from deskagent.schemas import Action
from deskagent.schemas.action import ScrollAction

Emit = Callable[[Callable[[], None]], None]


class InputPreflightError(RuntimeError):
    """The current driver call failed a check before issuing its first effect."""


class _NativeScope(local):
    owner: tuple[int, DesktopSession, Callable[[], object]] | None = None


_scope = _NativeScope()


@contextmanager
def _native_input_scope(
    session: DesktopSession, recheck: Callable[[], object]
) -> Iterator[None]:
    """Bind the executor's live dispatch and its cleanup to this thread/process."""
    previous = _scope.owner
    _scope.owner = os.getpid(), session, recheck
    try:
        yield
    finally:
        _scope.owner = previous


def _require_native_scope(*, cleanup: bool = False) -> Callable[[], object]:
    owner = _scope.owner
    if owner is None or owner[0] != os.getpid():
        raise InputPreflightError("native_dispatch_required")
    session = owner[1]
    if not session.uses_user_lock or not session.guarded:
        raise InputPreflightError("native_session_required")
    if not cleanup and not session.held:
        raise InputPreflightError("native_session_required")
    return owner[2]


def _recheck_native_input() -> None:
    """Reconfirm admission after a slow native import or pasteboard snapshot."""
    check = _require_native_scope()
    try:
        check()
    except Exception as error:
        raise InputPreflightError("native_admission_changed") from error


class MouseDriver(Protocol):
    """Executor-owned mouse adapter. An up releases only the held left button."""

    def move(self, x: int, y: int) -> None:
        """Move to logical desktop coordinates."""
        ...

    def click(self, x: int, y: int, button: str, count: int) -> None:
        """Post one click pair. Count is its ordinal in a multi-click sequence."""
        ...

    def down(self, x: int, y: int) -> None:
        """Begin a left-button drag at the validated start."""
        ...

    def drag_to(self, x: int, y: int) -> None:
        """Move a held left button to the validated destination."""
        ...

    def up(self, x: int, y: int) -> None:
        """Release a held button at the last attempted drag position."""
        ...

    def scroll(self, dx: int, dy: int, x: int, y: int) -> None:
        """Scroll at the given point by signed line units, positive right/up."""
        ...


def _checked_gui() -> ModuleType:
    """Load the pinned Darwin backend and check its emergency stop before input."""
    _require_native_scope()
    if sys.platform != "darwin":
        raise InputPreflightError("unsupported_platform")
    try:
        gui = import_module("pyautogui")
    except (ImportError, OSError, AssertionError) as error:
        raise InputPreflightError("backend_unavailable") from error
    if gui.FAILSAFE is not True:
        raise InputPreflightError("failsafe_disabled")
    try:
        gui.failSafeCheck()
    except gui.FailSafeException as error:
        raise InputPreflightError("desktop_failsafe") from error
    _recheck_native_input()
    return gui


def _hold(stack: ExitStack, down: Callable[[], None], up: Callable[[], None]) -> None:
    """Arrange release after a down, including a down whose delivery is uncertain."""
    try:
        down()
    except InputPreflightError:
        raise
    except BaseException:
        up()
        raise
    stack.callback(up)


class MacMouse:
    """Native mouse adapter for ControlledExecutor. Construction performs no I/O."""

    def move(self, x: int, y: int) -> None:
        """Move to a validated integer position without interpolated events."""
        gui = _checked_gui()
        gui.moveTo(x, y, _pause=False, logScreenshot=False)

    def click(self, x: int, y: int, button: str, count: int) -> None:
        """Post one click pair with its Darwin click-state (1, then 2 for double)."""
        quartz = _checked_gui().platformModule.Quartz
        if button == "left":
            native = quartz.kCGMouseButtonLeft
            down = quartz.kCGEventLeftMouseDown
            up = quartz.kCGEventLeftMouseUp
        elif button == "right":
            native = quartz.kCGMouseButtonRight
            down = quartz.kCGEventRightMouseDown
            up = quartz.kCGEventRightMouseUp
        else:
            raise InputPreflightError("unsupported_mouse_button")
        press = quartz.CGEventCreateMouseEvent(None, down, (x, y), native)
        release = quartz.CGEventCreateMouseEvent(None, up, (x, y), native)
        for event in (press, release):
            quartz.CGEventSetIntegerValueField(
                event, quartz.kCGMouseEventClickState, count
            )
        try:
            quartz.CGEventPost(quartz.kCGHIDEventTap, press)
        finally:
            quartz.CGEventPost(quartz.kCGHIDEventTap, release)

    def down(self, x: int, y: int) -> None:
        """Hold the left button at the validated drag start."""
        quartz = _checked_gui().platformModule.Quartz
        event = quartz.CGEventCreateMouseEvent(
            None, quartz.kCGEventLeftMouseDown, (x, y), quartz.kCGMouseButtonLeft
        )
        quartz.CGEventPost(quartz.kCGHIDEventTap, event)

    def drag_to(self, x: int, y: int) -> None:
        """Post one left-drag event at the validated end."""
        quartz = _checked_gui().platformModule.Quartz
        event = quartz.CGEventCreateMouseEvent(
            None, quartz.kCGEventLeftMouseDragged, (x, y), quartz.kCGMouseButtonLeft
        )
        quartz.CGEventPost(quartz.kCGHIDEventTap, event)

    def up(self, x: int, y: int) -> None:
        """Release at the last attempted drag point, including during cleanup."""
        _require_native_scope(cleanup=True)
        quartz = import_module("Quartz")
        event = quartz.CGEventCreateMouseEvent(
            None, quartz.kCGEventLeftMouseUp, (x, y), quartz.kCGMouseButtonLeft
        )
        quartz.CGEventPost(quartz.kCGHIDEventTap, event)

    def scroll(self, dx: int, dy: int, x: int, y: int) -> None:
        """Post a line-unit scroll at the checked position. Positive means right/up."""
        quartz = _checked_gui().platformModule.Quartz
        event = quartz.CGEventCreateScrollWheelEvent(
            None, quartz.kCGScrollEventUnitLine, 2, dy, dx
        )
        quartz.CGEventSetLocation(event, (x, y))
        _recheck_native_input()
        quartz.CGEventPost(quartz.kCGHIDEventTap, event)


_CLICKS = {
    "click": ("left", 1),
    "double_click": ("left", 2),
    "right_click": ("right", 1),
}
_DIRECTIONS = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}


def run_mouse(
    action: Action, points: tuple[tuple[int, int], ...], driver: MouseDriver, emit: Emit
) -> None:
    """Dispatch validated points to fixed operations, checking each new input."""
    request = action.root
    if request.action in _CLICKS:
        x, y = points[0]
        button, clicks = _CLICKS[request.action]
        for count in range(1, clicks + 1):
            emit(partial(driver.click, x, y, button, count))
    elif request.action == "move":
        emit(partial(driver.move, *points[0]))
    elif request.action == "drag":
        start, end = points
        release_at = start

        def move_held() -> None:
            nonlocal release_at
            release_at = end
            try:
                driver.drag_to(*end)
            except InputPreflightError:
                release_at = start
                raise

        with ExitStack() as stack:
            emit(
                partial(
                    _hold,
                    stack,
                    partial(driver.down, *start),
                    lambda: driver.up(*release_at),
                )
            )
            emit(move_held)
    elif isinstance(request, ScrollAction):
        dx, dy = _DIRECTIONS[request.parameters.direction]
        amount = request.parameters.amount
        emit(partial(driver.scroll, dx * amount, dy * amount, *points[0]))
    else:
        raise ValueError("unsupported_mouse_action")
