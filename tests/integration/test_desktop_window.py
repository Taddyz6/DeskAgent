"""Exercise the FRAME and CONTROL chain on a resettable, local-only window."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import PIL
import pytest
from PIL import Image

from deskagent.control.desktop_session import DesktopSession, DesktopSessionError
from deskagent.perception.coordinates import FrameCoordinates, StaleFrameError
from deskagent.perception.screenshot import CaptureError
from deskagent.safety.permissions import ControlBlocked
from deskagent.schemas import Action, ActionResult, Observation
from deskagent.schemas.action import Point
from deskagent.schemas.observation import LogicalBounds
from tests.fixtures.desktop_window.host import WindowHost, WindowReservation
from tests.fixtures.desktop_window.surface import run_live_window
from tests.fixtures.desktop_window.timing import measure_window


def _request(frame: Observation, kind: str, **params: object) -> Action:
    fields = {
        "action_id": f"{kind}-{frame.frame_id}",
        "frame_id": frame.frame_id,
        "action": kind,
        "target": "dedicated fixture",
        "expected_effect": "fixture receipt",
        "parameters": params,
    }
    if kind in {"click", "move", "double_click", "right_click", "drag"}:
        fields["coordinate_space"] = "model_pixels"
    return Action.model_validate(fields)


def _perform(
    reservation: WindowReservation,
    frame: Observation,
    action: Action,
    *,
    clipboard: bool = False,
) -> ActionResult:
    reservation.approve(action, frame, clipboard=clipboard)
    result = reservation.executor.execute(action, frame, dry_run=False)
    assert (result.action_id, result.frame_id) == (
        action.root.action_id,
        frame.frame_id,
    )
    return result


@pytest.fixture
def window(tmp_path: Path) -> WindowHost:
    """Create a synthetic host whose lock is private to this test."""
    return WindowHost(tmp_path / "locks" / "desktop.lock")


@pytest.mark.parametrize(
    ("scale", "origin", "raw_point", "desktop_point"),
    [(1, (20, 40), (60, 28), (80, 68)), (2, (-640, 32), (120, 56), (-580, 60))],
)
def test_model_point_hits_known_target_on_the_observed_window(
    tmp_path, scale, origin, raw_point, desktop_point
):
    host = WindowHost(tmp_path / "locks" / "desktop.lock", scale=scale, origin=origin)
    with host.reserve() as reservation:
        before = reservation.observe()
        assert reservation.accepts(before)
        assert reservation.current().frame_id == before.frame_id
        assert reservation.current().image_ref == before.image_ref
        mapping = FrameCoordinates(before)
        point = Point(x=60, y=28)
        for space, expected in (
            ("screenshot_pixels", raw_point),
            ("desktop_logical", desktop_point),
        ):
            mapped = mapping.convert(
                point, "model_pixels", space, current=reservation.current()
            )
            assert (mapped.x, mapped.y) == expected
        with Image.open(BytesIO(reservation.resolve(before.image_ref))) as image:
            assert image.size == (320, 200)
            assert image.getpixel((60, 28)) == (36, 107, 170)

        click = _request(before, "click", x=60, y=28)
        assert reservation.executor.preview(click, before).points == (desktop_point,)
        assert reservation.executor.execute(click, before).status == "DRY_RUN"
        assert host.input.event_count == host.surface.hits == 0
        assert _perform(reservation, before, click).status == "EXECUTED"

        after = reservation.observe()
        assert after.frame_id != before.frame_id and after.image_ref != before.image_ref
        with Image.open(BytesIO(reservation.resolve(after.image_ref))) as image:
            assert image.getpixel((60, 28)) == (27, 128, 79)
        assert (host.surface.hits, host.surface.status) == (1, "target")


def test_target_right_edge_is_outside(window):
    with window.reserve() as reservation:
        for x, expected_hits in ((111, 1), (112, 1)):
            frame = reservation.observe()
            click = _request(frame, "click", x=x, y=28)
            assert _perform(reservation, frame, click).status == "EXECUTED"
            assert window.surface.hits == expected_hits


@pytest.mark.parametrize(("scale", "origin"), [(1, (20, 40)), (2, (-640, 32))])
def test_input_shortcut_scroll_and_reset_have_window_receipts(tmp_path, scale, origin):
    window = WindowHost(tmp_path / "locks" / "desktop.lock", scale=scale, origin=origin)
    with window.reserve() as reservation:

        def act(kind, *, clipboard=False, **params):
            before = reservation.observe()
            result = _perform(
                reservation,
                before,
                _request(before, kind, **params),
                clipboard=clipboard,
            )
            assert result.status == "EXECUTED"

        initial = reservation.resolve(reservation.observe().image_ref)
        window.clipboard.text = "fixture clipboard"
        act("click", x=60, y=28)
        act("click", x=50, y=70)
        assert window.surface.focused
        act("type", text="Ab7!?")
        assert (window.surface.text, window.surface.status) == ("Ab7!?", "input")
        assert window.clipboard.writes == 0
        act("hotkey", keys=("cmd", "a"))
        assert window.surface.selected_all
        act("type", text="中文", clipboard=True)
        assert (window.surface.text, window.surface.status) == ("中文", "input")
        assert (window.clipboard.text, window.clipboard.writes) == (
            "fixture clipboard",
            1,
        )
        act("hotkey", keys=("backspace",))
        assert (window.surface.text, window.surface.status) == ("中", "backspace")
        act("move", x=90, y=120)
        act("scroll", direction="down", amount=3)
        assert (window.surface.scroll_offset, window.surface.status) == (3, "scroll")
        assert reservation.resolve(reservation.observe().image_ref) != initial
        act("click", x=250, y=176)
        assert (
            window.surface.hits,
            window.surface.text,
            window.surface.scroll_offset,
        ) == (0, "", 0)
        assert not window.surface.focused and not window.surface.selected_all
        assert window.surface.status == "ready"
        assert reservation.resolve(reservation.observe().image_ref) == initial


def test_session_only_binds_exact_observation_and_newest_frame(window):
    with window.reserve() as reservation:
        before = reservation.observe()
        click = _request(before, "click", x=60, y=28)
        reservation.approve(click, before)
        clone = before.model_copy()
        assert not reservation.accepts(clone)
        assert (
            reservation.executor.execute(click, clone, dry_run=False).status
            == "BLOCKED"
        )
        after = reservation.observe()
        assert reservation.accepts(after) and not reservation.accepts(before)
        with pytest.raises(StaleFrameError):
            FrameCoordinates(before).check_current(reservation.current())
        with pytest.raises(CaptureError):
            reservation.resolve(before.image_ref)
        assert (
            reservation.executor.execute(click, before, dry_run=False).status
            == "BLOCKED"
        )
        assert window.input.event_count == 0


def test_secondary_click_double_click_and_drag_have_distinct_feedback(window):
    with window.reserve() as reservation:
        for kind, params, hits, status in (
            ("right_click", {"x": 60, "y": 28}, 0, "right_click"),
            ("double_click", {"x": 60, "y": 28}, 2, "target"),
            (
                "drag",
                {"start": {"x": 60, "y": 28}, "end": {"x": 50, "y": 120}},
                2,
                "drop",
            ),
        ):
            before = reservation.observe()
            assert (
                _perform(reservation, before, _request(before, kind, **params)).status
                == "EXECUTED"
            )
            assert (window.surface.hits, window.surface.status) == (hits, status)


def test_out_of_band_capture_cannot_relabel_a_new_image_as_the_approved_frame(window):
    with window.reserve() as reservation:
        before = reservation.observe()
        click = _request(before, "click", x=60, y=28)
        reservation.approve(click, before)
        changed = reservation.service.capture(
            display_id=before.display_id, region=window.bounds
        )
        assert changed.observation.frame_id != before.frame_id
        assert reservation.accepts(before)
        result = reservation.executor.execute(click, before, dry_run=False)
        assert result.status == "BLOCKED"
        assert window.input.event_count == 0


@pytest.mark.parametrize("invalidate", ["switch_window", "revoke", "cancel"])
def test_lost_window_or_reservation_denies_cached_pixels_and_input(window, invalidate):
    with window.reserve() as reservation:
        before = reservation.observe()
        click = _request(before, "click", x=60, y=28)
        reservation.approve(click, before)
        if invalidate == "switch_window":
            window.switch_window("unapproved-window")
        elif invalidate == "revoke":
            reservation.revoke()
        else:
            reservation.executor.cancel()
        assert reservation.capture_epoch(None) is None
        assert reservation.capture_epoch(window.bounds) is None
        with pytest.raises(CaptureError):
            reservation.current()
        with pytest.raises(CaptureError):
            reservation.resolve(before.image_ref)
        assert (
            reservation.executor.execute(click, before, dry_run=False).status
            == "BLOCKED"
        )
        assert window.input.event_count == window.surface.hits == 0
    if invalidate == "switch_window":
        with pytest.raises(CaptureError):
            with window.reserve():
                pytest.fail("the unapproved window acquired a new reservation")
        window.switch_window("fixture-window")
        with window.reserve() as restored:
            assert restored.accepts(restored.observe())


def test_capture_region_and_cancel_are_bound_to_their_reservation(window):
    with window.reserve() as reservation:
        before = reservation.observe()
        old_epoch = reservation.capture_epoch
        old_service = reservation.service
        old_executor = reservation.executor
        revoke_old = reservation.revoke
        token = old_epoch(None)
        assert token and old_epoch(window.bounds) == token
        outside = LogicalBounds(x=-641, y=32, width=320, height=200)
        assert old_epoch(outside) is None
        with pytest.raises(CaptureError):
            old_service.capture(display_id=before.display_id, region=outside)
        before = reservation.observe()
        assert old_service.resolve(before.image_ref)
    with window.reserve() as reservation:
        after = reservation.observe()
        assert reservation.capture_epoch(window.bounds) not in {None, token}
        assert old_epoch(None) is None and old_epoch(window.bounds) is None
        with pytest.raises(CaptureError):
            old_service.resolve(before.image_ref)
        with pytest.raises(CaptureError):
            old_service.capture(display_id=after.display_id, region=window.bounds)
        old_executor.cancel()
        revoke_old()
        assert reservation.accepts(after)
        click = _request(after, "click", x=60, y=28)
        assert _perform(reservation, after, click).status == "EXECUTED"
        assert window.surface.hits == 1


def test_competing_host_cannot_observe_while_the_window_is_reserved(tmp_path):
    lock = tmp_path / "locks" / "desktop.lock"
    first, other = WindowHost(lock), WindowHost(lock)
    with first.reserve() as first_owner:
        frame = first_owner.observe()
        first_token = first_owner.capture_epoch(first.bounds)
        assert first_token
        with pytest.raises(DesktopSessionError, match="busy"):
            with other.reserve():
                pytest.fail("both fixture hosts acquired the same lock")
        assert first_owner.accepts(frame)
    with other.reserve() as next_owner:
        assert next_owner.capture_epoch(other.bounds) not in {None, first_token}
        assert next_owner.accepts(next_owner.observe())


def test_pixel_authorization_is_limited_to_the_booked_part_of_the_window(window):
    # A partial reservation in the same window excludes unrelated controls.
    region = LogicalBounds(x=-630, y=42, width=108, height=40)
    with window.reserve(region=region) as reservation:
        frame = reservation.observe()
        assert (frame.origin_x, frame.origin_y) == (-630, 42)
        assert (frame.logical_width, frame.logical_height) == (108, 40)
        assert reservation.capture_epoch(region) == reservation.capture_epoch(None)
        assert reservation.capture_epoch(window.bounds) is None
        with pytest.raises(CaptureError):
            reservation.observe(region=window.bounds)
        assert not reservation.held
        with pytest.raises(CaptureError):
            reservation.resolve(frame.image_ref)


def test_old_executor_cannot_interrupt_a_fresh_reservation(window):
    with window.reserve() as reservation:
        reservation.observe()
        old = reservation.executor
    with window.reserve() as reservation:
        frame = reservation.observe()
        click = _request(frame, "click", x=60, y=28)
        reservation.approve(click, frame)
        assert old.execute(click, frame, dry_run=False).status == "BLOCKED"
        assert reservation.accepts(frame)
        old.cancel()
        assert (
            reservation.executor.execute(click, frame, dry_run=False).status
            == "EXECUTED"
        )
        assert window.surface.hits == 1


@pytest.mark.parametrize(
    "early_release", [False, True], ids=["normal_exit", "early_release"]
)
def test_retired_reservation_callbacks_leave_new_owner_and_approval_intact(
    tmp_path, early_release
):
    lock = tmp_path / "locks" / "desktop.lock"
    host, competitor = WindowHost(lock), WindowHost(lock)
    with ExitStack() as first:
        old = first.enter_context(host.reserve())
        before = old.observe()
        read = old.current
        resolve = old.resolve
        approve = old.approve
        observe = old.observe
        execute = old.executor.execute
        capture_epoch = old.capture_epoch
        if early_release:
            old.revoke()
        else:
            first.close()

        with host.reserve() as fresh:
            frame = fresh.observe()
            click = _request(frame, "click", x=60, y=28)
            different = _request(frame, "click", x=60, y=70)
            fresh.approve(click, frame)

            def deliver_old_callbacks():
                with pytest.raises(CaptureError):
                    read()
                for ref in (before.image_ref, frame.image_ref):
                    with pytest.raises(CaptureError):
                        resolve(ref)
                with pytest.raises(ControlBlocked, match="approval_mismatch"):
                    approve(different, frame)
                with pytest.raises(DesktopSessionError):
                    observe()
                assert capture_epoch(None) is None
                assert execute(click, frame, dry_run=False).status == "BLOCKED"
                assert (
                    old.executor.execute(click, frame, dry_run=False).status
                    == "BLOCKED"
                )
                with pytest.raises(CaptureError):
                    old.service.resolve(frame.image_ref)
                old.executor.cancel()
                old.revoke()

            with ThreadPoolExecutor(max_workers=1) as callbacks:
                callbacks.submit(deliver_old_callbacks).result(timeout=5)
            first.close()  # May retire the old context while the new one is still open.
            assert not old.accepts(frame)
            assert fresh.accepts(frame)
            assert fresh.current().frame_id == frame.frame_id
            assert fresh.resolve(frame.image_ref)
            with pytest.raises(DesktopSessionError, match="busy"):
                with competitor.reserve():
                    pytest.fail("retiring the first reservation released the new lock")
            assert host.input.event_count == 0
            assert (
                fresh.executor.execute(click, frame, dry_run=False).status == "EXECUTED"
            )
            assert host.surface.hits == 1
            assert fresh.observe().frame_id != frame.frame_id


def test_keyboard_focus_outside_the_observed_region_cannot_receive_input(window):
    with window.reserve() as reservation:
        before = reservation.observe()
        assert (
            _perform(reservation, before, _request(before, "click", x=60, y=70)).status
            == "EXECUTED"
        )
        assert window.surface.focused
        region = LogicalBounds(x=-630, y=42, width=108, height=40)
        frame = reservation.observe(region=region)
        result = _perform(reservation, frame, _request(frame, "type", text="hidden"))
        assert result.status == "BLOCKED"
        assert window.surface.text == ""


@pytest.mark.parametrize(
    ("change", "error"), [("expire", "stale_frame"), ("deny", "permission_denied")]
)
def test_changed_permission_or_expired_frame_prevents_click(window, change, error):
    with window.reserve() as reservation:
        before = reservation.observe()
        click = _request(before, "click", x=60, y=28)
        reservation.approve(click, before)
        if change == "expire":
            window.clock.advance(6)
        else:
            window.accessibility = False
        result = reservation.executor.execute(click, before, dry_run=False)
        assert (result.status, result.error) == ("BLOCKED", error)
        assert window.surface.hits == window.input.event_count == 0
        assert not reservation.held


def test_revoke_mid_text_stops_at_first_character_and_reports_uncertainty(
    window, monkeypatch
):
    with window.reserve() as reservation:
        frame = reservation.observe()
        focus = _request(frame, "click", x=60, y=70)
        assert _perform(reservation, frame, focus).status == "EXECUTED"
        revoke = reservation.revoke
        write = window.input.write_char

        def write_then_revoke(char):
            write(char)
            revoke()

        monkeypatch.setattr(window.input, "write_char", write_then_revoke)
        before = reservation.observe()
        result = _perform(reservation, before, _request(before, "type", text="abc"))
        assert result.status == "UNCERTAIN"
        assert window.surface.text == "a"
        assert not reservation.held
        with pytest.raises(CaptureError):
            reservation.resolve(before.image_ref)


def test_confirmed_click_cannot_authorize_a_different_target(window):
    with window.reserve() as reservation:
        before = reservation.observe()
        click = _request(before, "click", x=60, y=28)
        reservation.approve(click, before)
        different = _request(before, "click", x=60, y=70)
        result = reservation.executor.execute(different, before, dry_run=False)
        assert (result.status, result.error) == ("BLOCKED", "approval_mismatch")
        assert window.input.event_count == 0


def test_unicode_requires_separate_clipboard_approval(window):
    with window.reserve() as reservation:
        frame = reservation.observe()
        assert (
            _perform(reservation, frame, _request(frame, "click", x=60, y=70)).status
            == "EXECUTED"
        )
        frame = reservation.observe()
        typed = _request(frame, "type", text="中文")
        events = window.input.event_count
        result = _perform(reservation, frame, typed)
        assert (result.status, result.error) == ("BLOCKED", "clipboard_denied")
        assert window.input.event_count == events
        assert window.surface.text == "" and window.clipboard.writes == 0


def test_100_attempts_keep_capture_and_delivery_denominators_separate():
    report = measure_window()
    assert (report.total, report.capture_succeeded, report.usable, report.failed) == (
        100,
        99,
        96,
        4,
    )
    assert (
        report.capture_failed,
        report.resize_failed,
        report.encode_failed,
        report.delivery_failed,
    ) == (1, 1, 1, 1)
    assert (report.within_limit, report.over_limit) == (89, 10)
    assert (report.max_ms, report.p50_ms, report.p95_ms) == (90, 20, 60)
    failures = [
        (s.failed_stage, s.capture_ms, s.resize_ms, s.encode_ms)
        for s in report.samples
        if s.error
    ]
    assert failures == [
        ("capture", 150, None, None),
        ("resize", 50, 7, None),
        ("encode", 90, 7, 11),
        ("delivery", 60, 7, None),
    ]
    assert all(
        (s.resize_ms, s.encode_ms) == (7, 11) for s in report.samples if not s.error
    )


@pytest.fixture
def manual_tk(tmp_path, monkeypatch):
    """Isolate the login lock in tmp_path and replace all Tk entry points."""
    monkeypatch.setattr("pwd.getpwuid", lambda uid: SimpleNamespace(pw_dir=tmp_path))
    tk = MagicMock(name="synthetic_tk")
    image_tk = MagicMock(name="synthetic_image_tk")
    monkeypatch.setitem(sys.modules, "tkinter", tk)
    monkeypatch.setitem(sys.modules, "PIL.ImageTk", image_tk)
    monkeypatch.setattr(PIL, "ImageTk", image_tk, raising=False)
    return tk


def test_manual_entry_requires_opt_in_before_lock_or_tk(
    tmp_path, monkeypatch, manual_tk
):
    monkeypatch.delenv("DESKAGENT_P1_WINDOW_MANUAL", raising=False)
    with pytest.raises(PermissionError):
        run_live_window()
    manual_tk.Tk.assert_not_called()
    assert not (tmp_path / "Library").exists()


def test_manual_entry_rejects_busy_login_lock_before_tk(monkeypatch, manual_tk):
    monkeypatch.setenv("DESKAGENT_P1_WINDOW_MANUAL", "1")
    with DesktopSession() as owner:
        with pytest.raises(DesktopSessionError, match="busy"):
            run_live_window()
        assert owner.held
    manual_tk.Tk.assert_not_called()


@pytest.mark.parametrize("lose_focus", [False, True])
def test_manual_entry_owns_login_lock_until_fake_window_is_destroyed(
    monkeypatch, manual_tk, lose_focus
):
    monkeypatch.setenv("DESKAGENT_P1_WINDOW_MANUAL", "1")
    root = manual_tk.Tk.return_value
    root_bindings = {}
    canvas_bindings = {}
    root.bind.side_effect = root_bindings.__setitem__
    manual_tk.Canvas.return_value.bind.side_effect = canvas_bindings.__setitem__
    manual_tk.StringVar.return_value.get.return_value = ""

    def check_exclusive():
        with pytest.raises(DesktopSessionError, match="busy"), DesktopSession():
            pass

    def create_under_lock():
        check_exclusive()
        return root

    def play_events():
        check_exclusive()
        target = SimpleNamespace(x=60, y=28)
        canvas_bindings["<ButtonPress-1>"](target)
        canvas_bindings["<ButtonRelease-1>"](target)
        if lose_focus:
            root_bindings["<Deactivate>"](SimpleNamespace(widget=root))

    manual_tk.Tk.side_effect = create_under_lock
    root.mainloop.side_effect = play_events
    root.destroy.side_effect = check_exclusive
    if lose_focus:
        with pytest.raises(InterruptedError):
            run_live_window()
    else:
        assert run_live_window().hits == 1
    manual_tk.Tk.assert_called_once_with()
    root.destroy.assert_called_once_with()
    with DesktopSession() as next_owner:
        assert next_owner.held


@pytest.mark.live_gui
@pytest.mark.skipif(
    os.environ.get("DESKAGENT_P1_WINDOW_MANUAL") != "1",
    reason="requires a reserved desktop and an operator for this fixture",
)
def test_operator_clicks_target_in_dedicated_window():
    """In the reserved slot, click the target once, then close the window."""
    try:
        surface = run_live_window()
    except ImportError as exc:
        if exc.name not in {"tkinter", "_tkinter"}:
            raise
        pytest.skip("use the local HTML fixture in the reserved slot")
    assert surface.hits == 1
