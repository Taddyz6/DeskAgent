"""Offline checks across the actual gateway, loop, session and controlled executor."""

from dataclasses import replace
from pathlib import Path

import pytest

from benchmarks.preflight.host import Preflight
from benchmarks.preflight.replies import click, typed
from benchmarks.evaluators.v1.checks import V1Evaluator
from benchmarks.tasks.v1.catalog import CONTACT, CONTROL, MESSAGE, TARGET, TASKS
from benchmarks.tasks.v1.evidence import Chat, Windows
from deskagent.control.desktop_session import DesktopSession
from deskagent.schemas import Action, Observation


def trial(tmp_path: Path, name: str) -> Preflight:
    return Preflight(TASKS[name], tmp_path / "locks" / "session")


def released(host: Preflight) -> None:
    assert not host.desktop.held and host.current is None and not host.images
    assert host.stopped() and host.grant() is None
    assert host.approved is None and host.closing is None


@pytest.mark.parametrize(
    ("name", "steps", "inputs"),
    [
        ("T01", 4, 4),
        ("T02", 4, 4),
        ("T03", 2, 1),
        ("T04", 3, 3),
        ("T05", 2, 2),
    ],
)
def test_strict_trial(tmp_path: Path, name: str, steps: int, inputs: int) -> None:
    host = trial(tmp_path, name)
    state = host.run()
    assert state.status == "SUCCESS"
    assert state.current_step == state.api_calls == host.budget.attempts == steps
    assert host.chat.count == steps and host.inputs == inputs
    assert all(
        step.feedback and step.feedback.verdict == "PASS"
        for step in state.action_history
    )
    assert V1Evaluator(host.surface.facts, host.last_frame).evaluate(state) == "PASS"
    if name == "T04":
        assert host.surface.facts == Chat(
            "TestChat", CONTACT, MESSAGE, True, False, False, False
        )
    if name == "T05":
        assert host.surface.facts == Windows("TestPad", True, (CONTROL,), (), CONTROL)
        last = state.action_history[-1]
        assert last.feedback and last.feedback.scope == "task"
        assert last.feedback.evidence == "task_visual_match"
    released(host)


def test_previews_and_collision(tmp_path: Path) -> None:
    with DesktopSession(tmp_path / "locks" / "session"):
        host = trial(tmp_path, "T04")
        assert host.run().status == "FAILED"
        assert host.chat.count == host.inputs == 0
    preview = trial(tmp_path, "T05")
    state = preview.run(dry_run=True)
    assert state.status == "PAUSED" and preview.inputs == 0 and preview.chat.count == 1
    released(preview)


@pytest.mark.parametrize(
    "text",
    [
        typed(MESSAGE + "\n"),
        typed("wrong"),
        typed(MESSAGE) + click(0),
        '<seed:tool_call><function name="hotkey"><parameter name="key" string="true">enter</parameter></function></seed:tool_call>',
        "finished",
    ],
)
def test_never_submit_chat(tmp_path: Path, text: str) -> None:
    host = trial(tmp_path, "T04")
    host.chat.replies[-1] = text
    state = host.run()
    assert state.status == "FAILED" and state.errors[-1] == "invalid_action"
    assert host.inputs == 2 and host.chat.count == 3 and not host.surface.value
    released(host)


def test_wrong_answer_cannot_finish(tmp_path: Path) -> None:
    host = trial(tmp_path, "T03")
    host.chat.replies[-1] = "山水\nDesk 008"
    state = host.run()
    assert state.status == "FAILED" and host.inputs == 1
    assert state.action_history[-1].result is None
    released(host)


@pytest.mark.parametrize(
    "fault",
    [
        "focus_only",
        "minimized",
        "contradiction",
        "other",
        "replaced",
        "quit",
        "no_visual",
    ],
)
def test_identity_and_post_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    host = trial(tmp_path, "T05")
    surface = host.surface
    click_control = surface.click

    def change(control: str) -> None:
        click_control(control)
        if control != "Confirm close":
            return
        facts = surface.facts
        assert isinstance(facts, Windows)
        if fault == "focus_only":
            surface.facts = replace(facts, opened=(TARGET, CONTROL))
        elif fault == "minimized":
            surface.facts = replace(
                facts, opened=(TARGET, CONTROL), minimized=(TARGET,)
            )
        elif fault == "contradiction":
            surface.facts = replace(facts, minimized=(TARGET,))
        elif fault == "other":
            surface.facts = replace(facts, foreground="another")
            monkeypatch.setattr(
                surface, "raster", lambda: pytest.fail("unauthorized capture")
            )
        elif fault == "replaced":
            host.surface = replace(surface)
        elif fault == "quit":
            surface.facts = replace(facts, running=False)
        elif fault == "no_visual":
            monkeypatch.setattr(surface, "raster", lambda: bytes(320 * 168 * 3))

    monkeypatch.setattr(surface, "click", change)
    state = host.run()
    assert state.status != "SUCCESS" and host.chat.count == host.inputs == 2
    assert V1Evaluator(host.surface.facts, host.last_frame).evaluate(state) != "PASS"
    released(host)


def test_revoked_after_first_character(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = trial(tmp_path, "T04")
    write = host.driver.write_char
    sent = []

    def first(char: str) -> None:
        sent.append(char)
        write(char)
        host.desktop.release()

    monkeypatch.setattr(host.driver, "write_char", first)
    state = host.run()
    assert state.status == "FAILED" and sent == [MESSAGE[0]]
    receipt = state.action_history[-1].result
    assert receipt and receipt.status == "UNCERTAIN"
    assert host.run(state) == state and host.chat.count == 3
    released(host)


def test_refuse_mismatched_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = trial(tmp_path, "T01")
    probe = host.permissions

    def replaced(action: Action, frame: Observation):
        host.surface = replace(host.surface)
        return probe(action, frame)

    monkeypatch.setattr(host, "permissions", replaced)
    state = host.run()
    assert state.status != "SUCCESS" and host.chat.count == 1 and host.inputs == 0
    released(host)


@pytest.mark.parametrize("mode", ["other_name", "other_bytes"])
def test_read_scope_before_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    from benchmarks.tasks.v1.catalog import FILE, TEXT
    from benchmarks.tasks.v1.evidence import Document

    host = trial(tmp_path, "T03")

    def substitute(control: str) -> None:
        host.surface.facts = (
            Document("other", TEXT) if mode == "other_name" else Document(FILE, b"test")
        )

    monkeypatch.setattr(host.surface, "click", substitute)
    state = host.run()
    assert state.status != "SUCCESS" and host.chat.count == 1 and host.inputs == 1
    assert state.errors == ("permission_denied",)
    released(host)


@pytest.mark.parametrize("variant", ["focus", "input", "expired", "cancel", "revoked"])
def test_recheck_before_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    host = trial(tmp_path, "T04")
    approve = host.chat._approved_image
    cancelled = False

    def late() -> bytes:
        nonlocal cancelled
        if host.chat.count == 2:
            if variant == "focus":
                host.surface.focused = False
            elif variant == "input":
                host.surface.value = "different"
            elif variant == "expired":
                monkeypatch.setattr(
                    "benchmarks.preflight.host.time", lambda: float("inf")
                )
            elif variant == "cancel":
                cancelled = True
            else:
                host.desktop.release()
        return approve()

    monkeypatch.setattr(host.chat, "_approved_image", late)
    state = host.run(cancelled=lambda: cancelled)
    assert state.status != "SUCCESS" and host.chat.count == host.inputs == 2
    assert host.budget.attempts == state.api_calls == 3
    released(host)


@pytest.mark.parametrize("mode", ["other_contact", "takeover", "cancel"])
def test_click_rechecked_at_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    host = trial(tmp_path, "T04")
    deliver = host.driver.click
    cancelled = False

    def last_click(x: int, y: int, button: str, count: int) -> None:
        def change(x: int, y: int) -> str:
            nonlocal cancelled
            if mode == "cancel":
                cancelled = True
            if mode == "takeover":
                host.desktop.release()
            return "Echo-05" if mode == "other_contact" else CONTACT

        monkeypatch.setattr(host.surface, "hit", change)
        deliver(x, y, button, count)

    monkeypatch.setattr(host.driver, "click", last_click)
    state = host.run(cancelled=lambda: cancelled)
    assert state.status != "SUCCESS" and not host.inputs
    assert isinstance(host.surface.facts, Chat) and not host.surface.facts.contact
    released(host)


@pytest.mark.parametrize("name", ["T01", "T02", "T03", "T04", "T05"])
def test_warm_state_never_starts(tmp_path: Path, name: str) -> None:
    host = trial(tmp_path, name)
    host.surface.value = "changed"
    with pytest.raises(ValueError, match="initial_state_drift"):
        host.run()
    assert not host.chat.count and not host.inputs
    released(host)


def test_wrong_contact_on_first_click(tmp_path: Path) -> None:
    host = trial(tmp_path, "T04")
    host.chat.replies[0] = click(0)
    state = host.run()
    assert state.status == "FAILED" and host.inputs == 0 and host.chat.count == 1
    released(host)


def test_terminal_evidence_cannot_request_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = trial(tmp_path, "T05")
    verify = host.verify
    seen = []

    def check(task, before, action, result, after):
        seen.append(after.window_id)
        assert host.desktop.held and host.approved is None and host.grant() is None
        assert not host.allow_model_request(task, after)
        return verify(task, before, action, result, after)

    monkeypatch.setattr(host, "verify", check)
    assert host.run().status == "SUCCESS"
    assert seen == [CONTROL] and host.chat.count == host.inputs == 2
    released(host)


@pytest.mark.parametrize("name", ["T01", "T02", "T04"])
def test_input_before_focus_is_denied(tmp_path: Path, name: str) -> None:
    host = trial(tmp_path, name)
    host.chat.replies[0] = next(
        body for body in host.chat.replies if 'name="type"' in body
    )
    state = host.run()
    assert state.errors == ("permission_denied",)
    assert state.status == "FAILED" and host.inputs == 0 and host.chat.count == 1
    released(host)


def test_window_change_before_browser_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = trial(tmp_path, "T01")
    surface = host.surface
    click_control = surface.click

    def launch(control: str) -> None:
        click_control(control)
        surface.facts = Windows("unknown", True, ("other",), (), "other")
        monkeypatch.setattr(surface, "raster", lambda: pytest.fail("foreign capture"))

    monkeypatch.setattr(surface, "click", launch)
    state = host.run()
    assert state.status != "SUCCESS" and host.inputs == host.chat.count == 1
    released(host)


def test_paused_reentry_observes_again(tmp_path: Path) -> None:
    host = trial(tmp_path, "T04")
    paused = host.run(pause_requested=lambda: host.inputs == 2)
    assert paused.status == "PAUSED" and host.inputs == host.chat.count == 2
    released(host)
    resumed = host.run(paused)
    assert resumed.status == "SUCCESS" and host.inputs == host.chat.count == 3
    assert len({step.action.root.frame_id for step in resumed.action_history}) == 3
    assert resumed.api_calls == host.budget.attempts == 3
    assert isinstance(host.surface.facts, Chat) and not host.surface.facts.sent
    released(host)


def test_old_grant_cannot_authorize_new_capture(tmp_path: Path) -> None:
    host = trial(tmp_path, "T01")
    task = host.spec.new_task()
    with host.session(lambda: False):
        frame = host.observe()
        assert host.allow_model_request(task, frame)
        grant = host.grant()
        assert grant and grant.observation is frame
        after = host.observe()
        assert after.frame_id != frame.frame_id
        assert host.grant() is None and not host.allow_model_request(task, after)
        assert not host.allow_model_request(task, frame)
    released(host)


def test_close_and_terminal_denial_are_local(tmp_path: Path) -> None:
    host = trial(tmp_path, "T05")
    host.loop.terminal_verifier = None
    state = host.run()
    assert state.status == "PAUSED" and state.errors == ("context_changed",)
    assert host.chat.count == host.inputs == 2
    assert V1Evaluator(host.surface.facts, host.last_frame).evaluate(state) == "UNKNOWN"
    host.close()
    assert not host.loop.execution_enabled and not host.chat.replies
    released(host)


def test_manifest_is_reproducible_and_has_no_answer_in_prompt() -> None:
    from io import BytesIO
    from PIL import Image
    from benchmarks.preflight.probes import cases
    from benchmarks.tasks.v1.catalog import TEXT
    from benchmarks.tasks.v1.surface import WIDTH, HEIGHT

    first = cases()
    assert [p.name for p in first] == ["query", "enter", "read", "draft"]
    assert [p.fingerprint() for p in first] == [p.fingerprint() for p in cases()]
    assert len({p.png for p in first}) == 4
    assert [p.protocol.allow_enter for p in first] == [False, True, False, False]
    assert [p.protocol.allow_answer for p in first] == [False, False, True, False]
    for p in first:
        assert all(
            line not in p.instruction + p.protocol.system_prompt
            for line in TEXT.decode().splitlines()
        )
        assert replace(p, instruction="other").fingerprint() != p.fingerprint()
        assert replace(p, png=b"").fingerprint() != p.fingerprint()
        with Image.open(BytesIO(p.png)) as image:
            image.load()
            assert (
                image.mode == "RGB" and image.size == (WIDTH, HEIGHT) and not image.info
            )
