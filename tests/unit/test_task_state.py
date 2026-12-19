"""Offline state, dispatch ledger and redaction checks."""

import json
from io import StringIO

import pytest
from pydantic import ValidationError

from deskagent.agent.state import ERROR_CODES, HISTORY_WINDOW, advance
from deskagent.schemas import Action, ActionResult, Feedback, TaskState
from deskagent.schemas.task import StepRecord, TokenUsage
from deskagent.storage.logger import RunLog


def _task(**changes):
    return TaskState(
        task_id="task",
        instruction="Open the fixture",
        success_condition="Fixture visible",
        **changes,
    )


def _step(
    index=1,
    *,
    action="click",
    outcome="EXECUTED",
    verdict="PASS",
    scope="action",
    retries=0,
):
    ids = dict(action_id=f"a{index}", frame_id=f"f{index}")
    parameters = {
        "click": {"element_id": "button"},
        "wait": {"seconds": 1},
        "ask_user": {"reason": "Confirm"},
        "finish": {"result": "Done"},
    }
    request = Action.model_validate(
        dict(
            **ids,
            action=action,
            parameters=parameters[action],
            target="fixture",
            expected_effect="visible",
        )
    )
    result = None
    if outcome:
        error = {"UNCERTAIN": "interrupted", "BLOCKED": "stale_frame"}.get(outcome)
        result = ActionResult(**ids, status=outcome, execute_ms=1, error=error)
    feedback = None
    if verdict:
        feedback = Feedback(
            **ids,
            scope=scope,
            verdict=verdict,
            after_frame_id=f"f{index + 1}" if verdict != "UNKNOWN" else None,
            evidence="fixture",
            verify_ms=2,
        )
    return StepRecord(
        action=request,
        result=result,
        feedback=feedback,
        retry_count=retries,
        elapsed_ms=4,
    )


def test_start_pause_confirm_resume_and_cancel_create_frozen_snapshots():
    pending = _task()
    running = advance(pending, status="RUNNING")
    assert pending.status == "PENDING" and running is not pending
    with pytest.raises(ValidationError):
        running.current_step = 1
    ask = _step(action="ask_user", outcome=None, verdict=None)
    with pytest.raises(ValueError):
        advance(running, status="RUNNING", step=ask)
    waiting = advance(running, status="WAITING_FOR_USER", step=ask)
    paused = advance(advance(waiting, status="RUNNING"), status="PAUSED")
    for state in (waiting, paused):
        assert state.current_step == 1 and state.action_history == (ask,)
        with pytest.raises(ValueError):
            advance(state, status="RUNNING", step=_step(2))
        with pytest.raises(ValueError):
            advance(state, status="RUNNING", attempts=(None,))
        assert advance(state, status="CANCELLED").status == "CANCELLED"
        assert advance(state, status="RUNNING").api_calls == 0


@pytest.mark.parametrize("status", ["PENDING", "WAITING_FOR_USER", "SUCCESS", "STOP"])
def test_invalid_initial_transition(status):
    with pytest.raises(ValueError):
        advance(_task(), status=status)


@pytest.mark.parametrize("status", ["SUCCESS", "FAILED", "CANCELLED"])
def test_terminal_snapshots_are_absorbing(status):
    state = advance(_task(status="RUNNING"), status=status, step=_step(scope="task"))
    for destination in ("RUNNING", "PAUSED", status, "CANCELLED"):
        with pytest.raises(ValueError):
            advance(state, status=destination)


@pytest.mark.parametrize(
    "last",
    [
        None,
        _step(verdict=None),
        _step(scope="action"),
        _step(scope="task", verdict="FAIL"),
        _step(scope="task", verdict="UNKNOWN"),
        _step(action="finish", outcome=None, verdict=None),
        _step(action="finish", outcome=None, verdict="UNKNOWN", scope="task"),
        _step(outcome="UNCERTAIN", scope="task"),
    ],
)
def test_success_requires_conclusive_independent_goal_evidence(last):
    with pytest.raises(ValueError):
        advance(_task(status="RUNNING"), status="SUCCESS", step=last)


def test_only_last_step_can_prove_success_and_finish_has_no_receipt():
    state = advance(_task(status="RUNNING"), status="RUNNING", step=_step(scope="task"))
    with pytest.raises(ValueError):
        advance(state, status="SUCCESS", step=_step(2, verdict="UNKNOWN"))
    finish = _step(2, action="finish", outcome=None, scope="task")
    result = advance(state, status="SUCCESS", step=finish)
    assert result.status == "SUCCESS" and result.current_step == 2
    assert result.action_history[-1].result is None


def test_nested_unchecked_copies_cannot_bypass_frame_or_usage_checks():
    state = _task(status="RUNNING")
    step = _step(scope="task")
    for changes in ({"after_frame_id": "f1"}, {"action_id": "other"}):
        bad = step.feedback.model_copy(update=changes)
        with pytest.raises(ValueError):
            advance(
                state, status="SUCCESS", step=step.model_copy(update={"feedback": bad})
            )
    with pytest.raises(ValueError):
        advance(
            state.model_copy(update={"current_step": -1}),
            status="RUNNING",
            step=step,
        )
    with pytest.raises(ValueError):
        advance(
            state,
            status="FAILED",
            attempts=(TokenUsage.model_construct(input_tokens=-1),),
        )


def test_window_cannot_hide_duplicate_or_reset_step_limit():
    limit = HISTORY_WINDOW + 2
    state = _task(status="RUNNING", max_steps=limit)
    for index in range(1, limit + 1):
        if index == HISTORY_WINDOW + 1:
            with pytest.raises(ValueError):
                advance(state, status="RUNNING", step=_step(1))
        state = advance(state, status="RUNNING", step=_step(index), attempts=(None,))
    assert state.api_calls == state.current_step == limit
    assert state.action_history == tuple(_step(i) for i in range(3, limit + 1))
    with pytest.raises(ValueError):
        advance(state, status="RUNNING", step=_step(limit + 1))
    with pytest.raises(ValueError):
        advance(state, status="RUNNING", attempts=(None,))
    stopped = advance(state, status="FAILED", error="step_limit")
    assert stopped.errors == ("step_limit",)
    assert stopped.current_step == limit
    late = advance(state, status="FAILED", attempts=(None,), error="timeout")
    assert late.api_calls == limit + 1 and late.current_step == limit


def test_dispatches_are_counted_once_even_without_an_action():
    known = TokenUsage(
        input_tokens=10, output_tokens=4, cached_tokens=3, reasoning_tokens=1
    )
    first = advance(
        _task(status="RUNNING"),
        status="RUNNING",
        step=_step(retries=1),
        attempts=(known, known),
    )
    assert first.api_calls == 2 and first.retry_count == 1
    assert first.usage == TokenUsage(
        input_tokens=20, output_tokens=8, cached_tokens=6, reasoning_tokens=2
    )
    failed = advance(first, status="FAILED", attempts=(None, None), error="timeout")
    assert failed.current_step == 1 and failed.api_calls == 4
    assert failed.retry_count == 2 and failed.errors == ("timeout",)
    assert failed.usage is None
    refused = advance(first, status="FAILED", error="budget_exhausted")
    assert refused.api_calls == 2 and refused.usage == first.usage


def test_partial_unknowns_survive_later_known_receipts_and_pauses():
    partial = TokenUsage(input_tokens=0, output_tokens=2)
    full = TokenUsage(
        input_tokens=5, output_tokens=3, cached_tokens=1, reasoning_tokens=0
    )
    state = advance(_task(status="RUNNING"), status="PAUSED", attempts=(partial,))
    state = advance(
        advance(state, status="RUNNING"), status="RUNNING", attempts=(full,)
    )
    assert state.usage == TokenUsage(input_tokens=5, output_tokens=5)
    assert state.retry_count == 0
    state = advance(state, status="RUNNING", attempts=(None,), error="timeout")
    state = advance(state, status="RUNNING", attempts=(full,))
    assert state.usage is None and state.api_calls == 4


def test_dry_run_and_uncertain_outcomes_cannot_continue_automatically():
    dry = _step(outcome="DRY_RUN", verdict=None)
    state = _task(status="RUNNING")
    assert advance(state, status="PAUSED", step=dry).current_step == 1
    unknown = _step(outcome="UNCERTAIN", verdict="UNKNOWN")
    for step in (dry, unknown):
        with pytest.raises(ValueError):
            advance(state, status="RUNNING", step=step)
    stopped = advance(state, status="PAUSED", step=unknown, error="interrupted")
    assert stopped.errors == ("interrupted",)
    with pytest.raises(ValueError):
        advance(stopped, status="RUNNING")


def test_unknown_code_never_enters_error_summary():
    state = advance(_task(status="RUNNING"), status="FAILED", error="private detail")
    assert state.errors == ("unknown_error",)


def test_log_allows_only_classified_fields_and_aliases_all_identifiers():
    secret = "/private/synthetic"
    request = Action.model_validate(
        dict(
            action_id=secret,
            frame_id="data:image/png;base64,synthetic",
            action="type",
            parameters={"text": "clipboard-value"},
            target="sensitive-target",
            expected_effect="hidden-reasoning",
        )
    )
    step = StepRecord(
        action=request,
        result=ActionResult(
            action_id=secret,
            frame_id=request.root.frame_id,
            status="UNCERTAIN",
            error="fake-api-key",
            execute_ms=3,
        ),
        feedback=Feedback(
            action_id=secret,
            frame_id=request.root.frame_id,
            after_frame_id="private-after",
            scope="task",
            verdict="UNKNOWN",
            evidence="raw-exception",
            verify_ms=1,
        ),
        elapsed_ms=9,
    )
    state = TaskState(
        task_id=secret,
        instruction="private-instruction",
        success_condition="sensitive-goal",
        active_app="private-app",
        status="PAUSED",
        action_history=(step,),
        current_step=1,
        errors=("fake-api-key",),
        api_calls=2,
        usage=TokenUsage(input_tokens=10, output_tokens=3),
    )
    output = StringIO()
    log = RunLog(stream=output, error_codes=ERROR_CODES, live_api=True)
    log.record(state, elapsed_ms=12)
    log.record(advance(state, status="CANCELLED"), elapsed_ms=15)
    raw = output.getvalue()
    for private in (
        secret,
        request.root.frame_id,
        "clipboard-value",
        "sensitive-target",
        "hidden-reasoning",
        "fake-api-key",
        "private-after",
        "raw-exception",
        state.instruction,
        state.success_condition,
        state.active_app,
    ):
        assert private and private not in raw
    first, last = map(json.loads, raw.splitlines())
    assert first["task_id"] == last["task_id"]
    assert first["frame_id"] != first["after_frame_id"]
    assert first["step_id"] == 1 and first["action"] == "type"
    assert first["execution"] == "UNCERTAIN" and first["feedback"] == "UNKNOWN"
    assert first["api_calls"] == 2 and first["input_tokens"] == 10
    assert first["reasoning_tokens"] is None and first["step_ms"] == 9
    assert first["error"] == "unknown_error"
    assert last["status"] == "CANCELLED" and last["elapsed_ms"] == 15
    assert last["uncertain"] == 1 and last["inputs"] == 0
    assert "action" not in last and last["error"] is None


def test_counts_span_eviction_and_continuation_without_recounting_status_updates():
    state = _task(status="RUNNING")
    log = RunLog(error_codes=ERROR_CODES)
    for i in range(1, HISTORY_WINDOW + 2):
        state = advance(state, status="RUNNING", step=_step(i))
        log.record(state, elapsed_ms=i)
    state = advance(
        state,
        status="PAUSED",
        step=_step(HISTORY_WINDOW + 2, outcome="DRY_RUN", verdict=None),
    )
    log.record(state, elapsed_ms=15)
    event = log.record(advance(state, status="CANCELLED"), elapsed_ms=20)
    assert event["step_id"] == HISTORY_WINDOW + 2
    assert event["executions"] == event["inputs"] == HISTORY_WINDOW + 1
    assert event["previews"] == 1 and event["replayed"] == 0


@pytest.mark.parametrize("status", ["CANCELLED", "FAILED", "PAUSED"])
def test_preview_never_has_a_follow_up_frame(status):
    dry = _step(outcome="DRY_RUN", verdict="UNKNOWN")
    feedback = dry.feedback.model_copy(update={"after_frame_id": "fabricated"})
    with pytest.raises(ValueError):
        advance(
            _task(status="RUNNING"),
            status=status,
            step=dry.model_copy(update={"feedback": feedback}),
        )


def test_log_rejects_non_numeric_elapsed_time():
    output = StringIO()
    with pytest.raises(ValueError):
        RunLog(stream=output, error_codes=ERROR_CODES).record(
            _task(), elapsed_ms=float("inf")
        )
    assert output.getvalue() == ""


def test_completed_wait_is_not_an_input_and_replay_ledger_is_separate():
    task = _task(status="RUNNING")
    state = advance(task, status="RUNNING", step=_step(action="wait"))
    event = RunLog(error_codes=ERROR_CODES).record(state, elapsed_ms=10)
    assert event["executions"] == 1 and event["inputs"] == 0
    replay = advance(
        task,
        status="RUNNING",
        step=_step(),
        attempts=(None, TokenUsage(input_tokens=1)),
    )
    event = RunLog(error_codes=ERROR_CODES, replay=True).record(replay, elapsed_ms=20)
    assert event["api_calls"] == event["inputs"] == event["executions"] == 0
    assert event["simulated_api_calls"] == 2 and event["retry_count"] == 1
    assert event["replayed"] == 1 and event["input_tokens"] is None


@pytest.mark.parametrize(
    "code",
    [
        "uncertain_execution",
        "context_changed",
        "request_denied",
        "response_mismatch",
        "execution_blocked",
        "missing_window",
        "feedback_mismatch",
        "outside_region",
        "repeat_action",
        "adapter_error",
        "execution_disabled",
        "dependency_unavailable",
    ],
)
def test_loop_error_categories_survive_state_and_log_redaction(code):
    state = advance(_task(status="RUNNING"), status="FAILED", error=code)
    assert state.errors == (code,)
    assert RunLog(error_codes=ERROR_CODES).record(state, elapsed_ms=0)["error"] == code
    private = advance(_task(status="RUNNING"), status="FAILED", error=code + "/private")
    assert private.errors == ("unknown_error",)


def test_success_must_supply_new_step_even_if_previous_task_evidence_passed():
    running = _task(status="RUNNING")
    paused = advance(running, status="PAUSED", step=_step(scope="task"))
    resumed = advance(paused, status="RUNNING")
    with pytest.raises(ValueError):
        advance(resumed, status="SUCCESS")
    with pytest.raises(ValueError):
        advance(resumed, status="SUCCESS", step=paused.action_history[-1])
    assert (
        advance(resumed, status="SUCCESS", step=_step(3, scope="task")).current_step
        == 2
    )
    assert advance(paused, status="CANCELLED").status == "CANCELLED"
