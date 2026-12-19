"""Exercise the optional read-only terminal check with synthetic frames only."""

import pytest

from deskagent.agent.state import advance
from deskagent.feedback.verifier import VisualVerifier
from deskagent.schemas import Action, ActionResult, Feedback, Observation, TaskState
from tests.integration.test_react_loop import Replay


class _Switch(Replay):
    """A single input with a pre-approved read-only follow-up on a second window."""

    def __init__(self, kind: str = "click", **changes: object) -> None:
        super().__init__(kind, "click")
        self.changes = {"window_id": "remaining"} | changes
        self.loop.advance = advance
        self.loop.terminal_verifier = self
        self.loop.verifier = VisualVerifier(goal=self._unexpected)
        self.expected = "remaining"
        self.probes = 0

    @staticmethod
    def _unexpected(task: TaskState, frame: Observation) -> bool:
        pytest.fail("normal verifier must not be called on the new window")

    def observe(self) -> Observation:
        frame = super().observe()
        if len(self.frames) == 2:
            frame = frame.model_copy(update=self.changes)
            self.frames[-1] = self.source = frame
        return frame

    def verify(
        self,
        task: TaskState,
        before: Observation,
        action: Action,
        result: ActionResult | None,
        after: Observation | None,
    ) -> Feedback:
        self.probes += 1
        assert self.held and not self.stopped()
        assert before is self.frames[0] and after is self.source
        assert action is self.deliveries[0] and result and result.status == "EXECUTED"
        # Stand in for the host's independently bound identity and visual evidence.
        return VisualVerifier(
            goal=lambda state, frame: True
            if state == self.states[-1]
            and frame.window_id == self.expected
            and self.tiles[frame.image_ref] == (255, 0)
            else None
        ).verify(task, before, action, result, after)

    def settle(self, *, expected_inputs: int = 1, dry_run: bool = False) -> TaskState:
        final = self.run(dry_run=dry_run)
        assert len(self.predictions) == self.events.count("allow") == 1
        assert len(self.deliveries) == expected_inputs
        assert self.events.count("enter") == self.events.count("release") == 1
        assert not self.held and self.stopped() and self.source is None
        assert self.states == [self.states[0], final]
        assert self.states[0].status == "RUNNING" and self.states[0].current_step == 0
        assert final.current_step == 1 and final.status != "RUNNING"
        return final


def test_only_new_task_evidence_commits_success_with_the_receipt():
    host = _Switch()
    final = host.settle()
    assert final.status == "SUCCESS" and host.probes == 1
    step = final.action_history[-1]
    assert step.result and step.result.status == "EXECUTED"
    assert step.feedback and step.feedback.scope == "task"
    assert step.feedback.verdict == "PASS"
    assert step.feedback.after_frame_id == host.frames[1].frame_id
    assert host.run(final) == final and len(host.predictions) == 1


def test_disabled_verifier_keeps_context_pause():
    host = _Switch()
    host.loop.terminal_verifier = None
    paused = host.settle()
    assert paused.status == "PAUSED" and paused.errors == ("context_changed",)
    assert not host.probes


@pytest.mark.parametrize(
    "changes",
    [
        {"active_app": "browser"},
        {"active_app": None},
        {"display_id": "external"},
        {"window_id": None},
        {"window_bounds": None},
        {"image_ref": "image-1"},
        {"frame_id": "frame-1"},
        {"captured_at": 99.9},
        {"captured_at": 101.0},
    ],
)
def test_reject_invalid_cross_window_context_before_reading(changes):
    host = _Switch(**changes)
    final = host.settle()
    assert final.status == "PAUSED" and not host.probes
    assert final.errors in (("stale_frame",), ("context_changed",))


@pytest.mark.parametrize("kind", ["type", "wait", "finish"])
def test_never_use_non_click_for_terminal_check(kind):
    host = _Switch(kind)
    final = host.settle(expected_inputs=int(kind != "finish"))
    assert final.status == "PAUSED" and not host.probes


@pytest.mark.parametrize("status", ["UNCERTAIN", "BLOCKED", "FAILED"])
def test_failed_or_unverified_dispatch_never_probes(status):
    host = _Switch()
    host.result = status
    final = host.settle()
    assert final.status == "FAILED" and not host.probes and len(host.frames) == 1
    result = final.action_history[-1].result
    assert result and result.status == status


@pytest.mark.parametrize("field", ["action_id", "frame_id"])
def test_mismatched_receipt_is_uncertain_and_cannot_trigger_verification(
    monkeypatch, field
):
    host = _Switch()
    execute = host.execute

    def unrelated(*args, **kwargs):
        return execute(*args, **kwargs).model_copy(update={field: "other"})

    monkeypatch.setattr(host, "execute", unrelated)
    final = host.settle()
    assert final.status == "FAILED" and final.errors == ("uncertain_execution",)
    result = final.action_history[-1].result
    assert result and result.status == "UNCERTAIN"
    assert not host.probes and len(host.frames) == 1


def test_preview_has_no_follow_up():
    host = _Switch()
    final = host.settle(expected_inputs=0, dry_run=True)
    assert final.status == "PAUSED" and not host.probes and len(host.frames) == 1


def test_same_window_keeps_the_regular_verifier():
    host = _Switch(window_id="tiles")
    host.loop.verifier = VisualVerifier(goal=lambda state, frame: True)
    assert host.settle().status == "SUCCESS" and not host.probes


@pytest.mark.parametrize("missing", ["approval", "pixels"])
def test_missing_host_authorization_or_evidence_stops(missing):
    host = _Switch()
    if missing == "approval":
        host.expected = "another-window"
    else:
        host.tiles["image-2"] = (0, 0)
    final = host.settle()
    assert host.probes == 1 and final.status == "PAUSED"
    assert final.errors == ("context_changed",)


@pytest.mark.parametrize(
    ("changes", "status"),
    [
        ({"scope": "action"}, "PAUSED"),
        ({"verdict": "UNKNOWN"}, "PAUSED"),
        ({"verdict": "FAIL"}, "FAILED"),
        ({"action_id": "other"}, "FAILED"),
        ({"frame_id": "other"}, "FAILED"),
        ({"after_frame_id": "other"}, "FAILED"),
        ({"after_frame_id": None}, "FAILED"),
        ({"evidence": ""}, "FAILED"),
    ],
)
def test_terminal_feedback_cannot_resume_or_cross_bind(monkeypatch, changes, status):
    host = _Switch()
    verify = host.verify

    def altered(*args):
        return verify(*args).model_copy(update=changes)

    monkeypatch.setattr(host, "verify", altered)
    final = host.settle()
    assert final.status == status and host.probes == 1
    step = final.action_history[-1]
    assert step.result and step.result.status == "EXECUTED"
    assert step.feedback and step.feedback.verdict != "PASS"


@pytest.mark.parametrize(
    ("event", "status"),
    [
        ("exception", "FAILED"),
        ("cancel", "CANCELLED"),
        ("pause", "PAUSED"),
        ("timeout", "FAILED"),
        ("expired", "PAUSED"),
        ("focus", "PAUSED"),
        ("revoke", "PAUSED"),
    ],
)
def test_stop_during_read_only_check_keeps_receipt(monkeypatch, event, status):
    host = _Switch()
    verify = host.verify

    def interrupted(*args):
        feedback = verify(*args)
        if event == "exception":
            raise RuntimeError("private detail")
        if event == "timeout":
            host.now += host.loop.timeout_s
        if event == "expired":
            host.now += host.loop.max_frame_age_s + 1
        if event == "focus":
            host.source = None
        if event == "revoke":
            host.loop.terminal_verifier = None
        host.cancel = event == "cancel"
        host.pause = event == "pause"
        return feedback

    monkeypatch.setattr(host, "verify", interrupted)
    final = host.settle()
    assert final.status == status and host.probes == 1
    step = final.action_history[-1]
    assert step.result and step.result.status == "EXECUTED"
    assert step.feedback and step.feedback.verdict == "UNKNOWN"
    assert "private detail" not in str(final)


@pytest.mark.parametrize("late", [False, True])
def test_terminal_verifier_must_remain_pinned_before_dispatch(monkeypatch, late):
    host = _Switch()
    execute = host.execute
    if late:
        host.loop.terminal_verifier = None

    def replace(*args, **kwargs):
        host.loop.terminal_verifier = host if late else None
        return execute(*args, **kwargs)

    monkeypatch.setattr(host, "execute", replace)
    assert host.settle().status == "PAUSED" and not host.probes
