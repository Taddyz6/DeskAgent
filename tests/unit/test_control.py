"""Offline control checks using a synthetic Retina frame and recording peripherals."""

from contextlib import contextmanager
from dataclasses import replace

import pytest
from pydantic import ValidationError

from deskagent.schemas import Action, Observation


def frame(frame_id="frame_1"):
    return Observation(
        frame_id=frame_id,
        image_ref="synthetic",
        display_id="left",
        origin_x=-100,
        origin_y=10,
        logical_width=100,
        logical_height=80,
        pixel_width=200,
        pixel_height=160,
        captured_at=1000,
        capture_ms=1,
        active_app="Sandbox",
        window_id="target",
        window_bounds={"x": -90, "y": 20, "width": 75, "height": 60},
        capture_transform={
            "crop": {"x": 20, "y": 20, "width": 120, "height": 100},
            "model_width": 80,
            "model_height": 60,
            "pad_left": 10,
            "pad_right": 10,
            "pad_top": 5,
            "pad_bottom": 5,
        },
    )


def request(
    kind="click",
    params=None,
    space="desktop_logical",
    action_id="act_1",
    frame_id="frame_1",
):
    fields = dict(
        action=kind,
        action_id=action_id,
        frame_id=frame_id,
        target="fixture",
        expected_effect="fixture change",
        parameters={"x": -80, "y": 30} if params is None else params,
    )
    if space is not None:
        fields["coordinate_space"] = space
    return Action.model_validate(fields)


@pytest.mark.parametrize(
    ("space", "x", "y"),
    [
        ("normalized_1000", 500, 500),
        ("model_pixels", 40, 30),
        ("screenshot_pixels", 80, 70),
        ("desktop_logical", -60, 45),
    ],
)
def test_points_resolve_to_same_retina_desktop_position(space, x, y):
    from deskagent.safety.validator import ActionValidator

    action = request(params={"x": x, "y": y}, space=space)
    assert ActionValidator().points(action, frame()) == ((-60, 45),)


@pytest.mark.parametrize(
    ("space", "x", "y"),
    [
        ("model_pixels", 9, 20),
        ("model_pixels", 10, 55),
        ("desktop_logical", -30, 30),
        ("screenshot_pixels", 19, 80),
        ("screenshot_pixels", 200, 80),
    ],
)
def test_points_reject_excluded_edges_and_padding(space, x, y):
    from deskagent.safety.validator import ActionValidator

    with pytest.raises(ValueError):
        ActionValidator().validate(
            request(params={"x": x, "y": y}, space=space), frame()
        )


@pytest.mark.parametrize(
    ("kind", "params", "bad_params"),
    [
        ("type", {"text": "a"}, {"text": "x" * 4097}),
        ("move", {"x": -80, "y": 30}, {"x": float("nan")}),
        ("wait", {"seconds": 0}, {"seconds": float("inf")}),
    ],
)
def test_unchecked_pydantic_updates_are_rejected_before_dispatch(
    rig, kind, params, bad_params
):
    action = request(kind, params, "desktop_logical" if kind == "move" else None)
    changed = action.root.parameters.model_copy(update=bad_params)
    unchecked = action.model_copy(
        update={"root": action.root.model_copy(update={"parameters": changed})}
    )
    assert rig.execute(unchecked).status == "BLOCKED"
    assert not rig.session.held
    assert rig.device.events == []


class Clock:
    def __init__(self):
        self.now = 0.0
        self.after_wait = lambda: None

    def monotonic(self):
        return self.now

    def wall_time(self):
        return self.now + 1000

    def wait(self, cancelled, seconds):
        self.now += seconds
        self.after_wait()
        return cancelled.is_set()


class Peripherals:
    def __init__(self):
        self.events = []
        self.clipboard = "old"
        self.after_event = lambda: None

    def record(self, *values):
        self.events.append(values)
        self.after_event()

    def click(self, x, y, button, count):
        self.record("click", x, y, button, count)

    def move(self, x, y):
        self.record("move", x, y)

    def down(self, x, y):
        self.record("down", x, y)

    def drag_to(self, x, y):
        self.record("drag", x, y)

    def up(self, x, y):
        self.record("up", x, y)

    def scroll(self, dx, dy, x, y):
        self.record("scroll", dx, dy, x, y)

    def key_down(self, key):
        self.record("key_down", key)

    def key_up(self, key):
        self.record("key_up", key)

    def write_char(self, char):
        self.record("char", char)

    @contextmanager
    def temporary_text(self, text):
        old = self.clipboard
        self.clipboard = text
        self.record("clipboard", text)
        try:
            yield lambda: None
        finally:
            self.clipboard = old
            self.record("restore")


class Rig:
    def __init__(self, tmp_path, *, user_lock=False, **options):
        from deskagent.control.desktop_session import DesktopSession
        from deskagent.control.executor import ControlledExecutor
        from deskagent.safety.permissions import InputPermissions

        self.clock = Clock()
        self.session = DesktopSession(
            None if user_lock else tmp_path / "locks" / "desktop.lock",
            wall_time=self.clock.wall_time,
        )
        self.session.acquire()
        self.before = self.session.observe(frame)
        self.state = InputPermissions(
            approved_action=request(),
            source=self.before,
            current=self.before,
            authorized=True,
            accessibility=True,
            confirmed=True,
            clipboard=True,
            pointer=(-75, 40),
        )
        self.device = Peripherals()
        self.executor = ControlledExecutor(
            session=self.session,
            permissions=lambda a, o: self.probe(a, o),
            mouse=self.device,
            keyboard=self.device,
            clipboard=self.device,
            clock=self.clock,
            **options,
        )

    def probe(self, action, observation):
        return replace(self.state, approved_action=action, source=observation)

    def observe(self, name):
        observed = self.session.observe(
            lambda: frame(name).model_copy(
                update={"captured_at": self.clock.wall_time()}
            )
        )
        self.state = replace(self.state, current=observed)
        return observed

    def execute(self, action):
        return self.executor.execute(action, self.before, dry_run=False)


@pytest.fixture
def rig(tmp_path):
    rig = Rig(tmp_path)
    try:
        yield rig
    finally:
        rig.session.release()


@pytest.mark.parametrize(
    ("kind", "params", "space", "events"),
    [
        ("move", {"x": -75, "y": 45}, "desktop_logical", [("move", -75, 45)]),
        (
            "click",
            {"x": -75, "y": 45},
            "desktop_logical",
            [("click", -75, 45, "left", 1)],
        ),
        (
            "double_click",
            {"x": -75, "y": 45},
            "desktop_logical",
            [("click", -75, 45, "left", 1), ("click", -75, 45, "left", 2)],
        ),
        (
            "right_click",
            {"x": -75, "y": 45},
            "desktop_logical",
            [("click", -75, 45, "right", 1)],
        ),
        (
            "drag",
            {"start": {"x": -75, "y": 45}, "end": {"x": -50, "y": 30}},
            "desktop_logical",
            [("down", -75, 45), ("drag", -50, 30), ("up", -50, 30)],
        ),
        (
            "scroll",
            {"direction": "down", "amount": 4},
            None,
            [("scroll", 0, -4, -75, 40)],
        ),
        (
            "scroll",
            {"direction": "left", "amount": 2},
            None,
            [("scroll", -2, 0, -75, 40)],
        ),
        ("type", {"text": "aZ"}, None, [("char", "a"), ("char", "Z")]),
        (
            "type",
            {"text": "中文"},
            None,
            [
                ("clipboard", "中文"),
                ("key_down", "command"),
                ("key_down", "v"),
                ("key_up", "v"),
                ("key_up", "command"),
                ("restore",),
            ],
        ),
        (
            "hotkey",
            {"keys": ("backspace",)},
            None,
            [("key_down", "backspace"), ("key_up", "backspace")],
        ),
        (
            "hotkey",
            {"keys": ("cmd", "shift", "a")},
            None,
            [
                ("key_down", "command"),
                ("key_down", "shift"),
                ("key_down", "a"),
                ("key_up", "a"),
                ("key_up", "shift"),
                ("key_up", "command"),
            ],
        ),
    ],
)
def test_control_dispatch_and_no_replay(rig, kind, params, space, events):
    action = request(kind, params, space)
    assert rig.execute(action).status == "EXECUTED"
    assert rig.device.events == events
    assert rig.device.clipboard == "old"
    assert rig.session.held
    assert rig.execute(action).status == "BLOCKED"
    assert rig.device.events == events


@pytest.mark.parametrize(
    "kind,params,space",
    [
        ("click", {"x": -80, "y": 30}, "desktop_logical"),
        ("type", {"text": "中文"}, None),
        ("hotkey", {"keys": ("cmd", "v")}, None),
    ],
)
def test_default_preview_uses_no_live_dependencies(rig, kind, params, space):
    from deskagent.control.executor import ControlledExecutor

    rig.session.release()
    executor = ControlledExecutor()
    action = request(kind, params, space)
    preview = executor.preview(action, rig.before)
    assert preview.kind == kind
    assert preview.points == (((-80, 30),) if kind == "click" else ())
    assert executor.execute(action, rig.before).status == "DRY_RUN"
    assert rig.device.events == []
    assert rig.execute(action).status == "BLOCKED"
    assert rig.device.events == []


@pytest.mark.parametrize(
    "change",
    [
        {"authorized": False},
        {"accessibility": False},
        {"confirmed": False},
    ],
)
def test_permission_denial_releases_session_before_returning(rig, change):
    rig.state = replace(rig.state, **change)
    assert rig.execute(request()).status == "BLOCKED"
    assert not rig.session.held
    assert rig.device.events == []


@pytest.mark.parametrize(
    "change",
    [
        {"active_app": "Other"},
        {"window_id": "other"},
        {"origin_x": -101},
        {"pixel_width": 400},
        {"window_bounds": None},
    ],
)
def test_live_context_must_match_window_and_display(rig, change):
    rig.state = replace(rig.state, current=rig.state.current.model_copy(update=change))
    assert rig.execute(request()).status == "BLOCKED"
    assert not rig.session.held
    assert rig.device.events == []


@pytest.mark.parametrize("change", [{"frame_id": "earlier"}, {"image_ref": "other"}])
def test_host_probe_identity_rejects_another_frame_or_image(rig, change):
    rig.state = replace(rig.state, current=rig.before.model_copy(update=change))
    result = rig.execute(request())
    assert (result.status, result.error) == ("BLOCKED", "context_changed")
    assert rig.device.events == []
    assert not rig.session.held


def test_host_probe_identity_accepts_live_fields_copied_onto_source(rig):
    updated = rig.before.model_copy(
        update={"window_bounds": rig.before.window_bounds.model_copy()}
    )
    rig.state = replace(rig.state, current=updated)
    assert rig.execute(request()).status == "EXECUTED"
    assert rig.device.events == [("click", -80, 30, "left", 1)]


def test_host_probe_identity_rejects_old_source_with_correct_current(rig):
    previous = rig.before
    rig.before = rig.observe("new")
    action = request(frame_id="new")
    receipt = replace(
        rig.state, approved_action=action, source=previous, current=rig.before
    )
    rig.probe = lambda action, observation: receipt
    result = rig.execute(action)
    assert (result.status, result.error) == ("BLOCKED", "approval_mismatch")
    assert rig.device.events == []
    assert not rig.session.held


@pytest.mark.parametrize(
    "change",
    [
        {"params": {"x": -110, "y": 20}},
        {"frame_id": "earlier"},
        {"params": {"element_id": "missing"}, "space": None},
        {"kind": "hotkey", "params": {"keys": ("unknown",)}, "space": None},
        {"kind": "ask_user", "params": {"reason": "pause"}, "space": None},
        {"kind": "finish", "params": {"result": "done"}, "space": None},
    ],
)
def test_rejected_requests_send_no_input(rig, change):
    assert rig.execute(request(**change)).status == "BLOCKED"
    assert rig.device.events == []


@pytest.mark.parametrize(
    "kind,params",
    [
        ("unknown", {}),
        ("type", {"text": "x" * 4097}),
        ("move", {"x": float("nan"), "y": 0}),
        ("move", {"x": 0, "y": float("inf")}),
    ],
)
def test_invalid_wire_inputs_stop_at_schema_boundary(rig, kind, params):
    with pytest.raises(ValidationError):
        rig.execute(
            request(kind, params, "desktop_logical" if kind == "move" else None)
        )
    assert rig.device.events == []


@pytest.mark.parametrize("seconds", [-1, 60])
def test_future_and_expired_frame_send_no_input(rig, seconds):
    rig.clock.now = seconds
    assert rig.execute(request()).status == "BLOCKED"
    assert rig.device.events == []


def test_clipboard_permission_precedes_clipboard_access(rig):
    rig.state = replace(rig.state, clipboard=False)
    assert rig.execute(request("type", {"text": "中文"}, None)).status == "BLOCKED"
    assert rig.device.events == []


def test_scroll_rechecks_pointer_location(rig):
    rig.state = replace(rig.state, pointer=(200, 20))
    assert (
        rig.execute(request("scroll", {"direction": "up", "amount": 1}, None)).status
        == "BLOCKED"
    )
    assert rig.device.events == []


def test_scroll_refuses_same_window_drift_at_dispatch(rig):
    action = request("scroll", {"direction": "up", "amount": 1}, None)
    samples = iter([(-75, 40), (-75, 40), (-50, 45)])
    grant = rig.probe

    def probe(action, observation):
        return replace(grant(action, observation), pointer=next(samples, (-50, 45)))

    rig.probe = probe
    result = rig.execute(action)
    assert (result.status, rig.device.events) == ("BLOCKED", [])
    assert not rig.session.held


@pytest.mark.parametrize("when", ["import", "event_ready"])
def test_native_scroll_drift_stops_before_post(synthetic_darwin, when):
    stub = synthetic_darwin

    def move_pointer(*args):
        stub.rig.state = replace(stub.rig.state, pointer=(-50, 45))

    if when == "import":
        stub.on_import = move_pointer
    else:
        stub.quartz.CGEventSetLocation.side_effect = move_pointer
    action = request("scroll", {"direction": "down", "amount": 1}, None)
    result = stub.executor().execute(action, stub.rig.before, dry_run=False)
    assert (result.status, stub.quartz.CGEventPost.call_count) == ("BLOCKED", 0)
    assert not stub.rig.session.held


@pytest.mark.parametrize("kind", ["type", "hotkey", "wait"])
def test_external_session_release_prevents_next_input(rig, tmp_path, kind):
    from threading import Event, Thread

    from deskagent.control.desktop_session import DesktopSession

    paused, resume, revoked = Event(), Event(), Event()
    results = []

    def pause():
        paused.set()
        assert resume.wait(5)

    params = {
        "type": {"text": "abc"},
        "hotkey": {"keys": ("cmd", "a")},
        "wait": {"seconds": 1},
    }[kind]
    if kind == "wait":
        rig.clock.after_wait = pause
    else:
        rig.device.after_event = pause
    action = request(kind, params, None)
    worker = Thread(target=lambda: results.append(rig.execute(action)))

    def revoke():
        rig.session.release()
        revoked.set()

    other = DesktopSession(tmp_path / "locks" / "desktop.lock")
    worker.start()
    try:
        assert paused.wait(5)
        releaser = Thread(target=revoke)
        releaser.start()
        try:
            visible_during_action = revoked.wait(1)
            with pytest.raises(ValueError, match="busy"):
                other.acquire()
        finally:
            resume.set()
            releaser.join(5)
    finally:
        resume.set()
        worker.join(5)
        other.release()
    expected = {
        "type": ("UNCERTAIN", [("char", "a")]),
        "hotkey": ("UNCERTAIN", [("key_down", "command"), ("key_up", "command")]),
        "wait": ("BLOCKED", []),
    }
    assert (results[0].status, rig.device.events) == expected[kind]
    assert visible_during_action and not rig.session.held
    rig.session.acquire()
    assert not rig.session.accepts(rig.before)
    assert rig.session.accepts(rig.observe("recovered"))


def test_cancel_between_characters_stops_dispatch_and_preserves_uncertainty(rig):
    rig.device.after_event = rig.executor.cancel
    action = request("type", {"text": "abc"}, None)
    result = rig.execute(action)
    assert result.status == "UNCERTAIN"
    assert not rig.session.held
    assert rig.device.events == [("char", "a")]
    assert rig.execute(action).status == "BLOCKED"
    assert rig.device.events == [("char", "a")]


def test_cancel_between_clicks_suppresses_second_click(rig):
    rig.device.after_event = rig.executor.cancel
    result = rig.execute(request("double_click"))
    assert result.status == "UNCERTAIN"
    assert rig.device.events == [("click", -80, 30, "left", 1)]


def test_cancelled_drag_releases_held_button_before_unlock(rig):
    held = []

    def cancel():
        held.append(rig.session.guarded)
        rig.executor.cancel()

    rig.device.after_event = cancel
    result = rig.execute(
        request("drag", {"start": {"x": -80, "y": 30}, "end": {"x": -50, "y": 40}})
    )
    assert result.status == "UNCERTAIN"
    assert rig.device.events == [("down", -80, 30), ("up", -80, 30)]
    assert all(held)
    assert not rig.session.held


def test_focus_loss_after_modifier_unwinds_and_requires_new_observation(rig):
    action = request("hotkey", {"keys": ("command", "a")}, None)
    state = rig.state

    def lose_focus():
        rig.state = replace(
            state, current=state.current.model_copy(update={"window_id": "other"})
        )

    rig.device.after_event = lose_focus
    assert rig.execute(action).status == "UNCERTAIN"
    assert rig.device.events == [("key_down", "command"), ("key_up", "command")]
    assert not rig.session.held
    rig.state = state
    rig.session.acquire()
    assert rig.execute(request()).status == "BLOCKED"
    assert rig.session.held  # The obsolete request cannot revoke this new owner.
    rig.before = rig.observe("fresh")
    rig.device.after_event = lambda: None
    assert (
        rig.execute(request(action_id="act_new", frame_id="fresh")).status == "EXECUTED"
    )


def test_cancel_while_waiting_uses_fake_clock_and_releases(rig):
    rig.clock.after_wait = rig.executor.cancel
    result = rig.execute(request("wait", {"seconds": 10}, None))
    assert result.status == "BLOCKED"
    assert 0 < result.execute_ms < 10000
    assert not rig.session.held
    assert rig.device.events == []


def test_interval_wait_and_step_limit_are_per_executor(tmp_path):
    rig = Rig(tmp_path, interval_s=0.2, max_steps=2)
    try:
        assert rig.execute(request("wait", {"seconds": 0.3}, None)).status == "EXECUTED"
        rig.before = rig.observe("next")
        result = rig.execute(request(action_id="act_2", frame_id="next"))
        assert result.execute_ms == pytest.approx(200)
        assert rig.clock.now == pytest.approx(0.5)
        rig.before = rig.observe("last")
        assert (
            rig.execute(request(action_id="act_3", frame_id="last")).status == "BLOCKED"
        )
        assert len(rig.device.events) == 1
    finally:
        rig.session.release()


def test_unknown_outcome_is_redacted_and_cannot_be_replayed(rig):
    def disconnect():
        raise OSError("sensitive driver message")

    rig.device.after_event = disconnect
    action = request()
    result = rig.execute(action)
    assert result.status == "UNCERTAIN"
    assert "sensitive" not in result.model_dump_json()
    assert not rig.session.held
    rig.session.acquire()
    rig.before = rig.observe("next")
    assert rig.execute(request(frame_id="next")).status == "BLOCKED"
    assert len(rig.device.events) == 1


@pytest.mark.parametrize("changed", ["text", "frame"])
def test_confirmation_must_match_action_and_source_observation(rig, changed):
    approved = request("type", {"text": "yes"}, None)
    receipt = rig.probe(approved, rig.before)
    rig.probe = lambda action, observation: receipt
    if changed == "text":
        action = request("type", {"text": "different"}, None)
    else:
        rig.before = rig.observe("replacement")
        action = request("type", {"text": "yes"}, None, frame_id="replacement")
    assert rig.execute(action).status == "BLOCKED"
    assert not rig.session.held
    assert rig.device.events == []


def test_opaque_provider_failure_cannot_enter_receipt(rig):
    from deskagent.safety.permissions import ControlBlocked

    def bad_provider(action, observation):
        raise ControlBlocked("private host detail")

    rig.probe = bad_provider
    result = rig.execute(request())
    assert result.status == "FAILED"
    assert "private" not in result.model_dump_json()
    assert not rig.session.held
    assert rig.device.events == []


def test_cancelled_before_action_never_dispatches(rig):
    rig.executor.cancel()
    assert not rig.session.held
    assert rig.execute(request()).status == "BLOCKED"
    assert rig.device.events == []


def test_wait_interval_rechecks_confirmation_before_next_input(rig):
    assert rig.execute(request()).status == "EXECUTED"
    rig.before = rig.observe("next")

    def revoke():
        rig.state = replace(rig.state, confirmed=False)

    rig.clock.after_wait = revoke
    assert (
        rig.execute(request(frame_id="next", action_id="next_action")).status
        == "BLOCKED"
    )
    assert len(rig.device.events) == 1


def test_backend_failsafe_is_known_before_first_input(rig):
    from deskagent.control.mouse import InputPreflightError

    def failsafe(*args):
        raise InputPreflightError("corner")

    rig.device.click = failsafe
    assert rig.execute(request()).status == "BLOCKED"
    assert not rig.session.held
    assert rig.device.events == []


def test_fractional_window_excludes_rounded_target_and_checks_both_drag_ends(rig):
    from deskagent.schemas.observation import LogicalBounds
    from deskagent.safety.validator import ActionValidator

    fractional = rig.before.model_copy(
        update={"window_bounds": LogicalBounds(x=-89.25, y=20, width=10, height=10)}
    )
    with pytest.raises(ValueError):
        ActionValidator().points(request(params={"x": -89.25, "y": 24}), fractional)
    action = request("drag", {"start": {"x": -70, "y": 30}, "end": {"x": -29, "y": 30}})
    assert rig.execute(action).status == "BLOCKED"
    assert rig.device.events == []


class SyntheticPasteboard:
    """Single-format pasteboard with a change counter and observable payload reads."""

    plain = "public.utf8-plain-text"

    def __init__(self):
        self.value = None
        self.generation = 0
        self.reads = 0
        self.promised = False

    def replace(self, value):
        self.value = value
        self.generation += 1
        return self.generation

    def changeCount(self):
        return self.generation

    def types(self):
        return () if self.value is None else (self.plain,)

    def pasteboardItems(self):
        return () if self.promised or self.value is None else (self,)

    def dataForType_(self, kind):
        assert kind == self.plain
        self.reads += 1
        return self.value

    def declareTypes_owner_(self, kinds, owner):
        assert kinds == [self.plain]
        assert owner is None
        return self.replace(None)

    def setString_forType_(self, text, kind):
        return self.setData_forType_(text.encode("utf-8"), kind)

    def setData_forType_(self, data, kind):
        assert kind == self.plain
        self.value = data
        return True

    def clearContents(self):
        return self.replace(None)


@pytest.fixture
def synthetic_darwin(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from deskagent.control import keyboard, mouse
    from deskagent.control.executor import ControlledExecutor

    monkeypatch.setattr(
        "pwd.getpwuid", lambda uid: SimpleNamespace(pw_dir=str(tmp_path))
    )
    rig = Rig(tmp_path, user_lock=True)
    board = SyntheticPasteboard()
    quartz = Mock()
    quartz.CGEventCreateKeyboardEvent.side_effect = lambda source, key, down: (
        key,
        down,
    )
    quartz.kCGEventFlagMaskCommand = 1
    gui = SimpleNamespace(
        FAILSAFE=True,
        failSafeCheck=lambda: None,
        platformModule=SimpleNamespace(
            Quartz=quartz,
            keyboardMapping={
                "command": 0x37,
                "v": 0x09,
                "delete": 0x75,
                "backspace": 0x33,
            },
        ),
    )
    appkit = SimpleNamespace(
        NSPasteboardTypeString=board.plain,
        NSPasteboard=SimpleNamespace(generalPasteboard=lambda: board),
    )
    modules = {"Quartz": quartz, "AppKit": appkit, "pyautogui": gui}
    stub = SimpleNamespace(board=board, quartz=quartz, on_import=lambda name: None)

    def load_module(name):
        stub.on_import(name)
        return modules[name]

    monkeypatch.setattr(mouse, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(mouse, "import_module", load_module)
    monkeypatch.setattr(keyboard, "import_module", load_module)

    def executor(clipboard=None):
        return ControlledExecutor(
            session=rig.session,
            permissions=rig.probe,
            clock=rig.clock,
            clipboard=clipboard,
        )

    stub.rig = rig
    stub.executor = executor
    try:
        yield stub
    finally:
        rig.session.release()


def test_unguarded_native_methods_refuse_before_module_import(monkeypatch):
    from deskagent.control import keyboard, mouse

    def forbidden_import(name):
        pytest.fail(f"unguarded import of {name}")

    monkeypatch.setattr(mouse, "import_module", forbidden_import)
    monkeypatch.setattr(keyboard, "import_module", forbidden_import)
    with pytest.raises(mouse.InputPreflightError):
        mouse.MacMouse().click(1, 1, "left", 1)
    with pytest.raises(mouse.InputPreflightError):
        mouse.MacMouse().up(1, 1)
    with pytest.raises(mouse.InputPreflightError):
        keyboard.MacKeyboard().key_down("delete")
    with pytest.raises(mouse.InputPreflightError):
        keyboard.MacKeyboard().key_up("delete")
    with (
        pytest.raises(mouse.InputPreflightError),
        keyboard.MacClipboard().temporary_text("fixture"),
    ):
        pytest.fail("unguarded clipboard entry")


@pytest.mark.parametrize(("key", "code"), [("del", 0x75), ("backspace", 0x33)])
def test_darwin_delete_keys_post_the_correct_down_and_up(synthetic_darwin, key, code):
    from unittest.mock import call

    stub = synthetic_darwin
    action = request("hotkey", {"keys": (key,)}, None)
    result = stub.executor().execute(action, stub.rig.before, dry_run=False)
    assert result.status == "EXECUTED"
    tap = stub.quartz.kCGHIDEventTap
    assert stub.quartz.CGEventPost.call_args_list == [
        call(tap, (code, True)),
        call(tap, (code, False)),
    ]


@pytest.mark.parametrize("original", [None, b"original fixture"])
def test_darwin_paste_waits_for_consumption_then_restores(synthetic_darwin, original):
    from deskagent.control.keyboard import MacClipboard

    stub = synthetic_darwin
    board = stub.board
    board.replace(original)
    samples = []

    def consumed():
        samples.append(board.value)
        return len(samples) == 2

    clipboard = MacClipboard(
        allow_restore_plain_text=original is not None, paste_consumed=consumed
    )
    result = stub.executor(clipboard).execute(
        request("type", {"text": "中文"}, None), stub.rig.before, dry_run=False
    )
    assert result.status == "EXECUTED"
    assert samples == ["中文".encode()] * 2
    assert board.value == original
    assert board.reads == int(original is not None)
    assert [args.args[1] for args in stub.quartz.CGEventPost.call_args_list] == [
        (0x37, True),
        (0x09, True),
        (0x09, False),
        (0x37, False),
    ]


@pytest.mark.parametrize("new_owner", [False, True])
def test_darwin_uncertain_paste_preserves_current_owner(synthetic_darwin, new_owner):
    from deskagent.control.keyboard import MacClipboard

    stub = synthetic_darwin
    stub.board.replace(b"original fixture")

    def consumed():
        if new_owner:
            stub.board.replace(b"new fixture owner")
        return new_owner

    clipboard = MacClipboard(allow_restore_plain_text=True, paste_consumed=consumed)
    result = stub.executor(clipboard).execute(
        request("type", {"text": "中文"}, None), stub.rig.before, dry_run=False
    )
    assert result.status == "UNCERTAIN"
    assert stub.board.value == (
        b"new fixture owner" if new_owner else b"original fixture"
    )
    assert not stub.rig.session.held


@pytest.mark.parametrize("promised", [False, True])
def test_darwin_occupied_or_unavailable_clipboard_blocks_before_read(
    synthetic_darwin, promised
):
    from deskagent.control.keyboard import MacClipboard

    stub = synthetic_darwin
    initial = stub.board.replace(b"fixture")
    stub.board.promised = promised
    clipboard = MacClipboard(allow_restore_plain_text=promised)
    result = stub.executor(clipboard).execute(
        request("type", {"text": "中文"}, None), stub.rig.before, dry_run=False
    )
    assert result.status == "BLOCKED"
    assert stub.board.changeCount() == initial
    assert stub.board.reads == 0
    stub.quartz.CGEventPost.assert_not_called()


@pytest.mark.parametrize(
    "action",
    [
        request(),
        request("scroll", {"direction": "up", "amount": 1}, None),
    ],
)
def test_darwin_cancel_during_lazy_import_sends_no_input(synthetic_darwin, action):
    stub = synthetic_darwin
    executor = stub.executor()
    loads = []

    def cancel_during_import(name):
        loads.append(name)
        executor.cancel()

    stub.on_import = cancel_during_import
    result = executor.execute(action, stub.rig.before, dry_run=False)
    assert loads == ["pyautogui"]
    assert result.status == "BLOCKED"
    assert not stub.rig.session.held
    stub.quartz.CGEventPost.assert_not_called()


def test_overlapping_call_and_external_cancel_during_wait(rig):
    from threading import Event, Thread

    waiting = Event()
    results = []

    def wait_for_cancel(cancelled, seconds):
        waiting.set()
        assert cancelled.wait(5)
        return True

    rig.clock.wait = wait_for_cancel
    action = request("wait", {"seconds": 5}, None)
    worker = Thread(target=lambda: results.append(rig.execute(action)))
    worker.start()
    try:
        assert waiting.wait(5)
        assert rig.execute(request(action_id="parallel")).status == "BLOCKED"
        rig.executor.cancel()
    finally:
        rig.executor.cancel()
        worker.join(5)
    assert not worker.is_alive()
    assert [result.status for result in results] == ["BLOCKED"]
    assert not rig.session.held
    assert rig.device.events == []


def test_busy_executor_cannot_revoke_holder_during_dispatch(rig):
    from threading import Event, Thread

    from deskagent.control.executor import ControlledExecutor

    paused, resume = Event(), Event()
    results = []

    def wait_after_first_char():
        if len(rig.device.events) == 1:
            paused.set()
            assert resume.wait(5)

    rig.device.after_event = wait_after_first_char
    action = request("type", {"text": "ab"}, None)
    holder = Thread(target=lambda: results.append(rig.execute(action)))
    competitor = ControlledExecutor(
        session=rig.session, permissions=rig.probe, mouse=rig.device, clock=rig.clock
    )
    holder.start()
    try:
        assert paused.wait(5)
        refused = competitor.execute(request(), rig.before, dry_run=False)
        assert (refused.status, refused.error) == ("BLOCKED", "executor_busy")
    finally:
        resume.set()
        holder.join(5)
    assert (results[0].status, rig.device.events) == (
        "EXECUTED",
        [("char", "a"), ("char", "b")],
    )
    assert rig.session.accepts(rig.before)


def test_failed_executor_cleanup_cannot_release_a_reacquired_session(rig, tmp_path):
    from deskagent.control.desktop_session import DesktopSession

    original_guard = rig.session.guard

    @contextmanager
    def replace_owner_on_guard_exit(observation):
        try:
            with original_guard(observation):
                yield
        finally:
            rig.session.release()
            rig.session.acquire()
            rig.before = rig.observe("other_owner")

    rig.session.guard = replace_owner_on_guard_exit
    rig.state = replace(rig.state, confirmed=False)
    assert rig.execute(request()).status == "BLOCKED"
    assert rig.session.accepts(rig.before)
    with (
        pytest.raises(ValueError, match="busy"),
        DesktopSession(tmp_path / "locks" / "desktop.lock"),
    ):
        pytest.fail("old executor released the new owner's lock")


def test_idle_executor_cancellation_respects_newer_acquisition(rig):
    assert rig.execute(request()).status == "EXECUTED"
    rig.session.release()
    rig.session.acquire()
    new_frame = rig.observe("new_owner")
    rig.executor.cancel()
    assert rig.session.accepts(new_frame)
    assert rig.execute(request()).status == "BLOCKED"
    assert rig.session.accepts(new_frame)


@pytest.mark.parametrize(
    ("refusal", "status", "error"),
    [
        ("permission", "BLOCKED", "permission_denied"),
        ("stale_grant", "BLOCKED", "approval_mismatch"),
        ("outside_window", "BLOCKED", "invalid_action"),
        ("action_replay", "BLOCKED", "repeat_action_or_frame"),
        ("step_limit", "BLOCKED", "step_limit"),
        ("probe_error", "FAILED", "backend_failure"),
    ],
)
def test_old_executor_refusal_preserves_new_holders_frame_and_lock(
    rig, tmp_path, refusal, status, error
):
    from deskagent.control.desktop_session import DesktopSession
    from deskagent.control.executor import ControlledExecutor

    def former_probe(action, observation):
        grant = rig.probe(action, observation)
        if observation is rig.before:
            return grant
        if refusal == "stale_grant":
            return replace(grant, source=rig.before)
        if refusal == "probe_error":
            raise RuntimeError("synthetic probe failure")
        return replace(grant, authorized=False) if refusal == "permission" else grant

    former = ControlledExecutor(
        session=rig.session,
        permissions=former_probe,
        mouse=rig.device,
        clock=rig.clock,
        max_steps=1 if refusal == "step_limit" else 5,
    )
    assert former.execute(request(), rig.before, dry_run=False).status == "EXECUTED"
    rig.session.release()
    rig.session.acquire()
    fresh = rig.observe("holder_b")
    holder = ControlledExecutor(
        session=rig.session, permissions=rig.probe, mouse=rig.device, clock=rig.clock
    )

    rejected = request(
        params={"x": -100, "y": 30} if refusal == "outside_window" else None,
        action_id="act_1" if refusal == "action_replay" else "rejected",
        frame_id=fresh.frame_id,
    )
    result = former.execute(rejected, fresh, dry_run=False)
    assert (result.status, result.error) == (status, error)
    assert rig.device.events == [("click", -80, 30, "left", 1)]
    assert rig.session.accepts(fresh)
    former.cancel()
    assert rig.session.accepts(fresh)
    with (
        pytest.raises(ValueError, match="busy"),
        DesktopSession(tmp_path / "locks" / "desktop.lock"),
    ):
        pytest.fail("the new holder lost physical ownership")
    move = request(
        "move", {"x": -75, "y": 45}, action_id="holder_action", frame_id=fresh.frame_id
    )
    assert holder.execute(move, fresh, dry_run=False).status == "EXECUTED"
    assert rig.device.events == [("click", -80, 30, "left", 1), ("move", -75, 45)]


def test_reauthorized_executor_can_cancel_its_new_acquisition(rig, tmp_path):
    from deskagent.control.desktop_session import DesktopSession

    assert rig.execute(request()).status == "EXECUTED"
    rig.session.release()
    rig.session.acquire()
    rig.before = rig.observe("approved_again")
    assert (
        rig.execute(request(action_id="approved", frame_id="approved_again")).status
        == "EXECUTED"
    )
    rig.executor.cancel()
    assert not rig.session.accepts(rig.before)
    with DesktopSession(tmp_path / "locks" / "desktop.lock") as next_holder:
        assert next_holder.held


def test_used_frame_rejected_even_after_an_intervening_step(rig):
    assert rig.execute(request()).status == "EXECUTED"
    rig.before = rig.observe("second")
    assert (
        rig.execute(request(action_id="act_2", frame_id="second")).status == "EXECUTED"
    )
    rig.before = rig.observe("frame_1")
    assert rig.execute(request(action_id="act_3")).status == "BLOCKED"
    assert len(rig.device.events) == 2


@pytest.mark.parametrize("stage", ["probe", "interval", "dispatch"])
def test_interrupted_readmission_preserves_new_reservation(rig, tmp_path, stage):
    from deskagent.control.desktop_session import DesktopSession

    assert rig.execute(request()).status == "EXECUTED"
    rig.session.release()
    rig.session.acquire()
    fresh = rig.observe("later")
    probe = rig.probe

    def cancel_during_probe(action, before):
        rig.executor.cancel()
        return probe(action, before)

    def refuse_during_interval():
        rig.state = replace(rig.state, confirmed=False)

    if stage == "probe":
        rig.probe = cancel_during_probe
    elif stage == "interval":
        rig.clock.after_wait = refuse_during_interval
    else:
        rig.clock.now += 1
        confirmations = iter([True, True, False])

        def refuse_at_dispatch(action, before):
            return replace(probe(action, before), confirmed=next(confirmations, False))

        rig.probe = refuse_at_dispatch
    action = request(action_id="next", frame_id=fresh.frame_id)
    assert rig.executor.execute(action, fresh, dry_run=False).status == "BLOCKED"
    assert rig.device.events == [("click", -80, 30, "left", 1)]
    assert rig.session.accepts(fresh)
    with (
        pytest.raises(ValueError, match="busy"),
        DesktopSession(tmp_path / "locks" / "desktop.lock"),
    ):
        pytest.fail("readmission has not completed")


def test_cancel_releases_reauthorized_wait_before_any_input(rig, tmp_path):
    from deskagent.control.desktop_session import DesktopSession

    assert rig.execute(request()).status == "EXECUTED"
    rig.clock.now += 1  # Complete the inter-action interval before starting this wait.
    rig.session.release()
    rig.session.acquire()
    fresh = rig.observe("later")
    rig.clock.after_wait = rig.executor.cancel
    action = request(
        "wait", {"seconds": 1}, None, action_id="next", frame_id=fresh.frame_id
    )
    assert rig.executor.execute(action, fresh, dry_run=False).status == "BLOCKED"
    assert rig.device.events == [("click", -80, 30, "left", 1)]
    assert not rig.session.accepts(fresh)
    with DesktopSession(tmp_path / "locks" / "desktop.lock") as next_holder:
        assert next_holder.held


@pytest.mark.parametrize("interruption", ["permission", "cancel"])
def test_first_native_preflight_refusal_preserves_new_reservation(
    synthetic_darwin, interruption
):
    from deskagent.control.desktop_session import DesktopSession

    stub = synthetic_darwin
    rig = stub.rig
    former = stub.executor()
    rig.session.release()
    rig.session.acquire()
    fresh = rig.observe("holder_b")

    def interrupt_during_import(name):
        if interruption == "cancel":
            former.cancel()
        else:
            rig.state = replace(rig.state, authorized=False)

    stub.on_import = interrupt_during_import
    result = former.execute(request(frame_id=fresh.frame_id), fresh, dry_run=False)
    assert (result.status, result.error) == ("BLOCKED", "driver_preflight")
    stub.quartz.CGEventPost.assert_not_called()
    former.cancel()
    assert rig.session.accepts(fresh)
    with pytest.raises(ValueError, match="busy"), DesktopSession():
        pytest.fail("preflight refusal released the holder's temporary login lock")


@pytest.mark.parametrize("outcome", ["lost_receipt", "cancel"])
def test_uncertain_first_input_after_reauthorization_retires_reservation(rig, outcome):
    assert rig.execute(request()).status == "EXECUTED"
    rig.session.release()
    rig.session.acquire()
    fresh = rig.observe("next_owner")

    def lose_receipt():
        raise OSError("synthetic missing receipt")

    rig.device.after_event = (
        lose_receipt if outcome == "lost_receipt" else rig.executor.cancel
    )
    action = request(action_id="approved", frame_id=fresh.frame_id)
    result = rig.executor.execute(action, fresh, dry_run=False)
    assert result.status == "UNCERTAIN"
    assert rig.device.events == [("click", -80, 30, "left", 1)] * 2
    assert not rig.session.held


@pytest.mark.parametrize("replace_during", ["native_import", "event_preparation"])
def test_darwin_paste_owner_changes_before_v_down(synthetic_darwin, replace_during):
    stub = synthetic_darwin
    posted = stub.quartz.CGEventPost
    foreign = b"foreign fixture"
    replacements = []

    def replace_before_v():
        if not replacements:
            replacements.append(stub.board.replace(foreign))

    def on_import(name):
        if name == "pyautogui" and posted.call_count == 1:
            assert posted.call_args.args[1] == (0x37, True)
            replace_before_v()

    def on_flags(event, flags):
        if event == (0x09, True):
            replace_before_v()

    if replace_during == "native_import":
        stub.on_import = on_import
    else:
        stub.quartz.CGEventSetFlags.side_effect = on_flags

    result = stub.executor().execute(
        request("type", {"text": "中文"}, None), stub.rig.before, dry_run=False
    )
    assert [entry.args[1] for entry in posted.call_args_list] == [
        (0x37, True),
        (0x37, False),
    ]
    assert result.status == "UNCERTAIN"
    assert replacements == [stub.board.changeCount()]
    assert stub.board.value == foreign
    assert stub.board.reads == 0
    assert not stub.rig.session.held
