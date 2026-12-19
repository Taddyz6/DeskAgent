"""Executor-owned keyboard input and scoped macOS plain-text pasteboard access."""

import string
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from functools import partial
from importlib import import_module
from typing import Protocol

from deskagent.control.mouse import (
    Emit,
    InputPreflightError,
    _checked_gui,
    _hold,
    _recheck_native_input,
    _require_native_scope,
)
from deskagent.schemas import Action
from deskagent.schemas.action import HotkeyAction, TypeAction

_MODIFIERS = frozenset({"command", "shift", "option", "ctrl"})
_ALIASES = {
    "cmd": "command",
    "alt": "option",
    "opt": "option",
    "control": "ctrl",
    "return": "enter",
    "esc": "escape",
    "del": "delete",
}
_KEYS = (
    set(string.ascii_lowercase + string.digits + "-=[]\\;',./`")
    | _MODIFIERS
    | {
        "space",
        "tab",
        "enter",
        "escape",
        "backspace",
        "delete",
        "left",
        "right",
        "up",
        "down",
        "home",
        "end",
        "pageup",
        "pagedown",
    }
    | {f"f{index}" for index in range(1, 21)}
)
# Fallback for controlled fixtures with a previously verified paste latency.
_PASTE_SETTLE_SECONDS = 0.2


class KeyboardDriver(Protocol):
    """Injectable single-character and held-key operations for the executor."""

    def write_char(self, char: str) -> None:
        """Insert one printable ASCII character literally."""
        ...

    def key_down(self, key: str) -> None:
        """Press one normalized key."""
        ...

    def key_up(self, key: str) -> None:
        """Release a held key, including during cancellation cleanup."""
        ...


class Clipboard(Protocol):
    """Scoped replacement. The yielded check detects a change in ownership."""

    def temporary_text(self, text: str) -> AbstractContextManager[Callable[[], None]]:
        """Install text, restoring the original only while this writer owns it."""
        ...


def normalize_keys(keys: tuple[str, ...]) -> tuple[str, ...]:
    """Resolve macOS aliases and validate an ordered chord before its first key."""
    if not keys or len(keys) > 8 or any(not key.isascii() for key in keys):
        raise ValueError("unsupported_key")
    names = tuple(_ALIASES.get(key.lower(), key.lower()) for key in keys)
    if not _KEYS.issuperset(names) or len(set(names)) != len(names):
        raise ValueError("unsupported_key")
    if not _MODIFIERS.issuperset(names[:-1]):
        raise ValueError("invalid_chord")
    return names


def needs_clipboard(action: Action) -> bool:
    """Identify literal text pastes and recognized clipboard shortcuts for review."""
    request = action.root
    if isinstance(request, TypeAction):
        text = request.parameters.text
        return not (text.isascii() and text.isprintable())
    if isinstance(request, HotkeyAction):
        keys = normalize_keys(request.parameters.keys)
        command_or_control = "command" in keys or "ctrl" in keys
        return (command_or_control and keys[-1] in {"c", "v", "x"}) or (
            "shift" in keys and keys[-1] == "delete"
        )
    return False


class MacKeyboard:
    """Lazy native keyboard adapter for use within a single executor session."""

    def __init__(self) -> None:
        self._modifiers: set[str] = set()

    def write_char(self, char: str) -> None:
        """Post one printable ASCII character literally, independent of key layout."""
        quartz = _checked_gui().platformModule.Quartz
        press = quartz.CGEventCreateKeyboardEvent(None, 0, True)
        release = quartz.CGEventCreateKeyboardEvent(None, 0, False)
        for event in (press, release):
            quartz.CGEventKeyboardSetUnicodeString(event, 1, char)
        try:
            quartz.CGEventPost(quartz.kCGHIDEventTap, press)
        finally:
            quartz.CGEventPost(quartz.kCGHIDEventTap, release)

    def _key(
        self, key: str, *, down: bool, before_post: Callable[[], None] | None = None
    ) -> None:
        # Cleanup must release held keys even if the pointer reached a fail-safe
        # corner. No new key-down can pass without the normal fail-safe check.
        if down:
            gui = _checked_gui()
        else:
            _require_native_scope(cleanup=True)
            gui = import_module("pyautogui")
        quartz = gui.platformModule.Quartz
        code = gui.platformModule.keyboardMapping.get(key)
        if code is None:
            raise InputPreflightError("unsupported_native_key")
        event = quartz.CGEventCreateKeyboardEvent(None, code, down)
        if down and key in _MODIFIERS:
            self._modifiers.add(key)
        elif not down:
            self._modifiers.discard(key)
        flags = 0
        for modifier, flag in (
            ("command", quartz.kCGEventFlagMaskCommand),
            ("ctrl", quartz.kCGEventFlagMaskControl),
            ("option", quartz.kCGEventFlagMaskAlternate),
            ("shift", quartz.kCGEventFlagMaskShift),
        ):
            if modifier in self._modifiers:
                flags |= flag
        quartz.CGEventSetFlags(event, flags)
        if before_post is not None:
            before_post()
        quartz.CGEventPost(quartz.kCGHIDEventTap, event)

    def _paste_key_down(self, check_owner: Callable[[], None], held: ExitStack) -> None:
        def admit_paste() -> None:
            # Import, permission checks and event construction can all take time.
            # Arm release only once this paste is about to reach the event tap.
            check_owner()
            held.callback(self.key_up, "v")

        self._key("v", down=True, before_post=admit_paste)

    def key_down(self, key: str) -> None:
        """Press a normalized key, including accumulated chord modifier flags."""
        self._key(key, down=True)

    def key_up(self, key: str) -> None:
        """Release a held key during normal or interrupted chord cleanup."""
        self._key(key, down=False)


class MacClipboard:
    """Use an empty board or explicitly authorized single-format plain text."""

    def __init__(
        self,
        *,
        allow_restore_plain_text: bool = False,
        paste_consumed: Callable[[], bool] | None = None,
    ) -> None:
        self._allow_restore_plain_text = allow_restore_plain_text
        self._paste_consumed = paste_consumed

    def wait_for_paste(self, wait: Callable[[float], None]) -> None:
        """Wait for this paste's authorized fixture receipt, for up to two seconds.

        With no receipt probe, allow 200 ms for the controlled target to consume
        the paste. Target-specific latency needs separate live verification.
        """
        _require_native_scope()
        if self._paste_consumed is None:
            wait(_PASTE_SETTLE_SECONDS)
            return
        for _ in range(40):
            wait(0.05)
            _require_native_scope()
            if self._paste_consumed() is True:
                return
        raise RuntimeError("paste_not_observed")

    @contextmanager
    def temporary_text(self, text: str) -> Iterator[Callable[[], None]]:
        """Stage a Unicode paste and restore only the generation installed here.

        The default refuses any occupied board before reading item data.
        Opt in to backing up plain text only for an authorized fixture. Rich,
        mixed, or multi-item contents are refused even with that permission.
        """
        _checked_gui()
        appkit = import_module("AppKit")
        _recheck_native_input()
        board = appkit.NSPasteboard.generalPasteboard()
        initial = board.changeCount()
        # Legacy or promised data can advertise types without a usable item.
        # Refuse incomplete snapshots and avoid opening occupied boards by default.
        declared = board.types() or ()
        if declared and not self._allow_restore_plain_text:
            raise InputPreflightError("clipboard_scope")
        items = board.pasteboardItems() or ()
        plain = appkit.NSPasteboardTypeString
        original = None
        if items:
            if (
                not self._allow_restore_plain_text
                or len(items) != 1
                or tuple(items[0].types()) != (plain,)
                or any(kind != plain for kind in declared)
            ):
                raise InputPreflightError("clipboard_scope")
            _recheck_native_input()
            original = items[0].dataForType_(plain)
            if original is None:
                raise InputPreflightError("clipboard_unavailable")
        elif declared:
            raise InputPreflightError("clipboard_unavailable")
        _recheck_native_input()
        if board.changeCount() != initial:
            raise InputPreflightError("clipboard_changed")
        owner = board.declareTypes_owner_([plain], None)

        def check_owner() -> None:
            _require_native_scope()
            if board.changeCount() != owner:
                raise RuntimeError("clipboard_ownership_changed")

        def restore() -> None:
            _require_native_scope(cleanup=True)
            if board.changeCount() != owner:
                return
            if original is None:
                board.clearContents()
                return
            restore_owner = board.declareTypes_owner_([plain], None)
            if board.changeCount() == restore_owner:
                if not board.setData_forType_(original, plain):
                    raise RuntimeError("clipboard_restore_failed")

        try:
            with ExitStack() as installed:
                installed.callback(restore)
                check_owner()
                if not board.setString_forType_(text, plain):
                    raise RuntimeError("clipboard_write_failed")
                check_owner()
                yield check_owner
        except InputPreflightError as error:
            # Declaring types has already replaced the previous contents.
            raise RuntimeError("clipboard_interrupted") from error


def _chord(
    keys: tuple[str, ...],
    driver: KeyboardDriver,
    emit: Emit,
    check_owner: Callable[[], None] | None = None,
) -> None:
    with ExitStack() as held:

        def press(key: str) -> None:
            if check_owner is not None:
                check_owner()
                if key == "v" and isinstance(driver, MacKeyboard):
                    driver._paste_key_down(check_owner, held)
                    return
            _hold(held, partial(driver.key_down, key), partial(driver.key_up, key))

        for key in keys:
            emit(partial(press, key))


def run_keyboard(
    action: Action,
    driver: KeyboardDriver,
    clipboard: Clipboard,
    emit: Emit,
    wait: Callable[[float], None],
) -> None:
    """Dispatch literal text or a validated chord, releasing keys in reverse order."""
    request = action.root
    if isinstance(request, HotkeyAction):
        _chord(normalize_keys(request.parameters.keys), driver, emit)
    elif isinstance(request, TypeAction):
        text = request.parameters.text
        if needs_clipboard(action):
            with ExitStack() as stack:
                check_owner: Callable[[], None] | None = None

                def install() -> None:
                    nonlocal check_owner
                    check_owner = stack.enter_context(clipboard.temporary_text(text))

                emit(install)
                if not callable(check_owner):
                    raise RuntimeError("clipboard_ownership_unavailable")
                _chord(("command", "v"), driver, emit, check_owner)
                if isinstance(clipboard, MacClipboard):
                    clipboard.wait_for_paste(wait)
                else:
                    wait(_PASTE_SETTLE_SECONDS)
                check_owner()
        else:
            for char in text:
                emit(partial(driver.write_char, char))
    else:
        raise ValueError("unsupported_keyboard_action")
