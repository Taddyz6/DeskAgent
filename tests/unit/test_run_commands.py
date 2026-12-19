"""Exercise registered Typer commands with synthetic events and no external I/O."""

import json
import os
import signal
import sys
from io import StringIO
from threading import Timer
from time import monotonic

import pytest
import typer
from typer.testing import CliRunner

from deskagent.agent.state import advance
from deskagent.commands import run
from deskagent.commands.grounding import register_grounding
from deskagent.commands.run import register_run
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
from deskagent.schemas.task import StepRecord, TokenUsage

_PRIVATE = "/private/synthetic-secret"
_USAGE = TokenUsage(
    input_tokens=11, output_tokens=4, cached_tokens=3, reasoning_tokens=2
)


def _app(backend, *, locate=lambda _: None, live_locate=None, **options):
    app = typer.Typer(add_completion=False)
    register_run(app, run_task=backend, **options)
    register_grounding(app, locate=locate, live_locate=live_locate)
    return app


def _step(
    task,
    index,
    *,
    outcome="EXECUTED",
    verdict="PASS",
    scope="task",
    frame=None,
    point=False,
):
    ids = dict(action_id=f"a{index}", frame_id=frame or f"source-{index}")
    if point:
        parameters = {"x": index, "y": index}
    elif index == 1:
        parameters = {"element_id": "private-label"}
    else:
        parameters = {"text": "clipboard data"}
    payload = dict(
        **ids,
        action="click" if point or index == 1 else "type",
        target=task.instruction,
        expected_effect="sensitive effect",
        parameters=parameters,
    )
    if point:
        payload["coordinate_space"] = "screenshot_pixels"
    candidate = Action.model_validate(payload)
    response = ModelResponse(
        task_id=task.task_id,
        request_id=f"mock-{index}",
        model_id="mock",
        frame_id=ids["frame_id"],
        action=candidate,
        latency_ms=1,
        raw_output_ref=_PRIVATE,
        usage=_USAGE,
    )
    result = ActionResult(
        **ids,
        status=outcome,
        execute_ms=1,
        error="interrupted" if outcome == "UNCERTAIN" else None,
    )
    feedback = None
    if verdict:
        feedback = Feedback(
            **ids,
            scope=scope,
            verdict=verdict,
            verify_ms=1,
            after_frame_id=None if verdict == "UNKNOWN" else f"after-{index}",
            evidence="private screen contents",
        )
    assert response.action is not None
    return StepRecord(
        action=response.action, result=result, feedback=feedback, elapsed_ms=3
    )


def _begin(task, on_state):
    running = advance(task, status="RUNNING")
    on_state(running)
    return running


def _preview(task, *, dry_run=True, cancelled, pause_requested, on_state):
    assert dry_run and not cancelled() and not pause_requested()
    state = _begin(task, on_state)
    result = advance(
        state,
        status="PAUSED",
        step=_step(state, 1, outcome="DRY_RUN", verdict=None),
    )
    on_state(result)
    return result


@pytest.mark.parametrize("options", [[], ["--dry-run"], ["--interactive"]])
def test_first_preview_is_mock_and_never_claims_success(options):
    stream = StringIO()
    result = CliRunner().invoke(
        _app(_preview, log_stream=stream),
        ["run", "Open Calculator", *options],
    )
    assert result.exit_code == 0, result.output
    for text in (
        "mock",
        "dry-run",
        "步骤 1/30",
        "PAUSED",
        "当前帧元素",
        "候选动作 click",
        "DRY_RUN",
        "仅预演",
        "预演 1",
        "真实输入 0",
        "真实执行 0",
        "API 调用 0",
    ):
        assert text in result.output
    assert "SUCCESS" not in result.output and "Open Calculator" not in result.output
    events = list(map(json.loads, stream.getvalue().splitlines()))
    assert len(events) == 2 and events[-1]["step_id"] == 1
    assert events[-1]["after_frame_id"] is None and events[-1]["api_calls"] == 0


def test_two_step_replay_distinguishes_execution_from_task_verification():
    stream = StringIO()
    dispatches = []

    def replay(task, *, dry_run=True, cancelled, pause_requested, on_state):
        assert not dry_run
        running = _begin(task, on_state)
        first = advance(running, status="RUNNING", step=_step(task, 1, scope="action"))
        dispatches.append(first.current_step)
        on_state(first)
        last = advance(first, status="SUCCESS", step=_step(task, 2))
        dispatches.append(last.current_step)
        on_state(last)
        return last

    result = CliRunner().invoke(
        _app(_preview, replay_task=replay, log_stream=stream),
        ["run", _PRIVATE, "--replay", "--max-steps", "2"],
    )
    assert result.exit_code == 0, result.output
    assert dispatches == [1, 2]
    for text in (
        "离线回放",
        "步骤 1/2",
        "步骤 2/2",
        "当前帧元素",
        "焦点控件",
        "候选动作 click",
        "候选动作 type",
        "EXECUTED",
        "action PASS",
        "task PASS",
        "SUCCESS",
        "新帧验证通过",
        "任务目标已达成",
        "步骤耗时 3.0 ms",
        "总耗时",
        "回放执行 2",
        "真实执行 0",
        "真实输入 0",
    ):
        assert text in result.output
    for sensitive in (
        _PRIVATE,
        "private-label",
        "sensitive effect",
        "clipboard data",
        "private screen contents",
    ):
        assert sensitive not in result.output + stream.getvalue()
    _, first, second = map(json.loads, stream.getvalue().splitlines())
    assert first["frame_id"] != first["after_frame_id"]
    assert second["frame_id"] != second["after_frame_id"]
    assert second["replayed"] == 2 and second["api_calls"] == 0


@pytest.mark.parametrize("verdict", ["FAIL", "UNKNOWN"])
def test_failed_verification_is_visible_and_returns_error(verdict):
    def failed(task, *, on_state, **kwargs):
        state = _begin(task, on_state)
        return advance(
            state,
            status="FAILED",
            step=_step(task, 1, verdict=verdict),
            error="verification_failed",
        )

    result = CliRunner().invoke(
        _app(_preview, replay_task=failed), ["run", "x", "--replay"]
    )
    assert result.exit_code == 1
    assert f"task {verdict}" in result.output and "verification_failed" in result.output
    assert "任务失败" in result.output and "SUCCESS" not in result.output


@pytest.mark.parametrize(
    "args",
    [
        [" "],
        ["x", "--max-steps", "0"],
        ["x", "--timeout", "0"],
        ["x", "--execute"],
        ["x", "--live-api"],
        ["x", "--execute", "--live-api"],
        ["x", "--replay"],
        ["x", "--dry-run", "--execute"],
        ["x", "--replay", "--execute"],
        ["x", "--replay", "--live-api"],
    ],
)
def test_invalid_parameters_and_missing_authorizations_never_fall_back(args):
    calls = []
    result = CliRunner().invoke(_app(lambda *a, **kw: calls.append(kw)), ["run", *args])
    assert result.exit_code == 2, result.output
    assert calls == []


def test_api_and_desktop_require_independently_bound_backends():
    calls = []

    def bind(model):
        def runner(task, *, dry_run=True, cancelled, pause_requested, on_state):
            calls.append((model, dry_run))
            state = _begin(task, on_state)
            return advance(state, status="WAITING_FOR_USER")

        return runner

    app = _app(bind("mock"), live_api_task=bind("api"), execute_task=bind("mock"))
    for flags in ([], ["--live-api", "--dry-run"], ["--execute"]):
        result = CliRunner().invoke(app, ["run", "x", *flags])
        assert result.exit_code == 3 and "待确认" in result.output
    denied = CliRunner().invoke(app, ["run", "x", "--live-api", "--execute"])
    assert denied.exit_code == 2 and "已拒绝" in denied.output
    assert calls == [("mock", True), ("api", True), ("mock", False)]


def _simulate_signal(signum):
    handler = signal.getsignal(signum)
    assert callable(handler)
    handler(signum, None)


def _frame(index):
    return Observation(
        frame_id=f"source-{index}",
        image_ref=f"memory-{index}",
        window_id=f"window-{index}",
        display_id="fixture",
        pixel_width=16,
        pixel_height=16,
        origin_x=0,
        origin_y=0,
        logical_width=16,
        logical_height=16,
        captured_at=index,
        capture_ms=1,
    )


@pytest.mark.parametrize("authorized", [True, False])
def test_same_session_pauses_reobserves_and_rechecks_before_more_dispatches(
    monkeypatch, authorized
):
    events: list[str] = []
    calls = []
    stream = StringIO()
    original = signal.getsignal(signal.SIGTSTP)
    validator = ActionValidator()
    frames = iter((_frame(1), _frame(2)))

    def wait(deadline):
        assert signal.getsignal(signal.SIGTSTP) is original
        assert events == ["observe-1", "authorize-1", "request-1", "input-1", "release"]
        events.append("continue")
        return True

    monkeypatch.setattr(run, "_continue_before", wait)

    def backend(task, *, dry_run=True, cancelled, pause_requested, on_state):
        calls.append(task)
        assert not dry_run and not cancelled() and not pause_requested()
        state = _begin(task, on_state)
        i = len(calls)
        frame = next(frames)
        events.append(f"observe-{i}")
        if task.action_history:
            with pytest.raises(ValueError, match="frame_mismatch"):
                validator.validate(task.action_history[-1].action, frame)
        events.append(f"authorize-{i}")
        if frame.window_id == "window-2" and not authorized:
            return advance(state, status="FAILED", error="not_authorized")
        events.append(f"request-{i}")
        step = _step(task, i, scope="action" if i == 1 else "task", point=True)
        validator.validate(step.action, frame)
        events.append(f"input-{i}")
        if i == 1:
            state = advance(
                state,
                status="RUNNING",
                step=step,
                attempts=(_USAGE, _USAGE),
            )
            on_state(state)
            _simulate_signal(signal.SIGTSTP)
            assert pause_requested()
            paused = advance(state, status="PAUSED")
            on_state(paused)
            events.append("release")
            return paused
        return advance(state, status="SUCCESS", step=step, attempts=(_USAGE,))

    result = CliRunner().invoke(
        _app(_preview, live_execute_task=backend, log_stream=stream),
        ["run", "x", "--live-api", "--execute", "--interactive"],
    )
    assert len(calls) == 2, result.output
    before, resumed = calls
    assert resumed.status == "PAUSED" and resumed.task_id == before.task_id
    assert (
        resumed.current_step == 1
        and resumed.api_calls == 2
        and resumed.retry_count == 1
    )
    assert resumed.action_history[-1].action.root.frame_id == "source-1"
    assert events[5:8] == ["continue", "observe-2", "authorize-2"]
    logs = list(map(json.loads, stream.getvalue().splitlines()))
    paused, restarted = logs[2:4]
    assert paused["status"] == "PAUSED" and restarted["status"] == "RUNNING"
    assert paused["inputs"] == restarted["inputs"] == 1
    assert paused["api_calls"] == restarted["api_calls"] == 2
    assert logs[-1]["retry_count"] == 1
    if authorized:
        assert result.exit_code == 0 and events[8:] == ["request-2", "input-2"]
        assert logs[-1]["input_tokens"] == 33 and logs[-1]["inputs"] == 2
    else:
        assert result.exit_code == 1 and "not_authorized" in result.output
        assert events[8:] == [] and logs[-1]["inputs"] == 1


def test_resume_rejects_old_context_and_preserves_the_last_step():
    def backend(task, *, on_state, **kwargs):
        state = _begin(task, on_state)
        if not task.current_step:
            return advance(state, status="PAUSED", step=_step(task, 1, scope="action"))
        return advance(state, status="SUCCESS", step=_step(task, 2, frame="after-1"))

    result = CliRunner().invoke(
        _app(_preview, replay_task=backend),
        ["run", "x", "--replay", "--interactive"],
        input="c\n",
    )
    assert result.exit_code == 1 and "SUCCESS" not in result.output
    assert "累计步骤 1" in result.output


@pytest.mark.parametrize("interrupt", ["signal", "exception", "prompt"])
def test_cancellation_stops_new_requests_and_restores_handlers(interrupt):
    original = signal.getsignal(signal.SIGINT)
    calls = []

    def backend(task, *, on_state, cancelled, **kwargs):
        state = _begin(task, on_state)
        calls.append(task.task_id)
        if interrupt == "prompt":
            return advance(state, status="WAITING_FOR_USER")
        if interrupt == "exception":
            raise KeyboardInterrupt
        _simulate_signal(signal.SIGINT)
        if not cancelled():
            calls.append("unexpected request")
        return advance(state, status="CANCELLED")

    result = CliRunner().invoke(
        _app(backend), ["run", "x", "--interactive"], input="q\n"
    )
    assert signal.getsignal(signal.SIGINT) is original
    assert result.exit_code == 130 and "CANCELLED" in result.output
    assert "已发出的请求或操作可能仍会完成" in result.output
    assert len(calls) == 1


def test_timeout_is_cumulative_across_pause(monkeypatch):
    now = [0]
    calls = []
    monkeypatch.setattr(run, "monotonic", lambda: now[0])

    def wait(deadline):
        assert deadline == 3
        now[0] = 4
        return True

    def backend(task, *, cancelled, on_state, **kwargs):
        calls.append(task)
        assert not cancelled()
        now[0] = 2
        return advance(_begin(task, on_state), status="PAUSED")

    monkeypatch.setattr(run, "_continue_before", wait)
    result = CliRunner().invoke(
        _app(backend), ["run", "x", "--timeout", "3", "--interactive"]
    )
    assert len(calls) == 1 and result.exit_code == 1
    assert "task_timeout" in result.output and "4000.0 ms" in result.output


def test_max_steps_prevents_reentry_on_pause():
    calls = []

    def backend(task, *, on_state, **kwargs):
        calls.append(task)
        state = _begin(task, on_state)
        return advance(state, status="PAUSED", step=_step(task, 1, scope="action"))

    result = CliRunner().invoke(
        _app(_preview, replay_task=backend),
        ["run", "x", "--replay", "--max-steps", "1", "--interactive"],
        input="c\n",
    )
    assert len(calls) == 1 and result.exit_code == 1
    assert "step_limit" in result.output and "累计步骤 1" in result.output


def test_uncertain_outcome_stops_interactive_replay():
    def backend(task, *, on_state, **kwargs):
        return advance(
            _begin(task, on_state),
            status="PAUSED",
            step=_step(task, 1, outcome="UNCERTAIN", verdict="UNKNOWN"),
        )

    result = CliRunner().invoke(
        _app(_preview, replay_task=backend),
        ["run", "x", "--replay", "--interactive"],
        input="c\n",
    )
    assert result.exit_code == 1 and "需人工核实" in result.output
    assert "输入 c" not in result.output


@pytest.mark.parametrize("failure", [TimeoutError, RuntimeError])
def test_backend_exception_body_is_never_printed(failure):
    def backend(*args, **kwargs):
        raise failure(_PRIVATE)

    result = CliRunner().invoke(_app(backend), ["run", "x"])
    assert result.exit_code == 1 and "FAILED" in result.output
    assert _PRIVATE not in result.output


def test_grounding_help_default_and_explicit_api_selection():
    calls = []

    def locate(target):
        calls.append(target)
        return Point(x=3, y=4)

    app = _app(_preview, locate=locate)
    runner = CliRunner()
    help_result = runner.invoke(app, ["grounding", "--help"])
    assert help_result.exit_code == 0 and "target" in help_result.output.lower()
    result = runner.invoke(app, ["grounding", _PRIVATE])
    assert (
        result.exit_code == 0 and "mock" in result.output and "dry-run" in result.output
    )
    assert "(3.0, 4.0)" in result.output and _PRIVATE not in result.output
    for option in ("--live-api", "--execute"):
        assert runner.invoke(app, ["grounding", _PRIVATE, option]).exit_code == 2
    assert calls == [_PRIVATE]
    live = _app(_preview, live_locate=locate)
    assert runner.invoke(live, ["grounding", "x", "--live-api"]).exit_code == 0
    assert calls == [_PRIVATE, "x"]


@pytest.mark.parametrize(
    "point", [None, Point(x=-1, y=1), Point.model_construct(x=float("nan"), y=0)]
)
def test_grounding_rejects_missing_or_invalid_points(point):
    result = CliRunner().invoke(
        _app(_preview, locate=lambda _: point), ["grounding", _PRIVATE]
    )
    assert result.exit_code == 1 and _PRIVATE not in result.output


@pytest.mark.parametrize(
    "failure,code", [(TimeoutError, 1), (RuntimeError, 1), (KeyboardInterrupt, 130)]
)
def test_grounding_hides_backend_failures(failure, code):
    def locate(target):
        raise failure(target)

    result = CliRunner().invoke(_app(_preview, locate=locate), ["grounding", _PRIVATE])
    assert result.exit_code == code and _PRIVATE not in result.output


@pytest.mark.parametrize(
    "interrupted,late_status,expected,code",
    [
        (True, "SUCCESS", "CANCELLED", 130),
        (False, "SUCCESS", "FAILED", 1),
        (False, "CANCELLED", "FAILED", 1),
    ],
)
def test_stop_wins_over_late_receipt_without_discarding_counts(
    monkeypatch, interrupted, late_status, expected, code
):
    now = [0]
    stream = StringIO()
    monkeypatch.setattr(run, "monotonic", lambda: now[0])

    def backend(task, *, on_state, cancelled, **kwargs):
        state = _begin(task, on_state)
        if interrupted:
            _simulate_signal(signal.SIGINT)
        else:
            now[0] = 180
        assert cancelled()
        late = advance(state, status=late_status, step=_step(task, 1), attempts=(None,))
        on_state(late)
        return late

    result = CliRunner().invoke(
        _app(_preview, live_execute_task=backend, log_stream=stream),
        ["run", "x", "--execute", "--live-api"],
    )
    assert result.exit_code == code, result.output
    assert "SUCCESS" not in result.output
    _, last = map(json.loads, stream.getvalue().splitlines())
    assert last["status"] == expected
    assert last["error"] == ("cancelled" if interrupted else "task_timeout")
    assert last["api_calls"] == last["inputs"] == last["step_id"] == 1


def test_log_sink_failure_is_sanitized_and_never_retried():
    writes = []

    class BrokenStream(StringIO):
        def write(self, line):
            writes.append(line)
            raise OSError(_PRIVATE)

    result = CliRunner().invoke(_app(_preview, log_stream=BrokenStream()), ["run", "x"])
    assert len(writes) == 1
    assert result.exit_code == 1 and "日志" in result.output
    assert _PRIVATE not in result.output and _PRIVATE not in str(result.exception)


def test_exception_after_final_callback_is_a_run_failure():
    def backend(task, *, on_state, **kwargs):
        state = _begin(task, on_state)
        on_state(advance(state, status="SUCCESS", step=_step(task, 1)))
        raise RuntimeError(_PRIVATE)

    result = CliRunner().invoke(
        _app(_preview, replay_task=backend), ["run", "x", "--replay"]
    )
    assert result.exit_code == 1 and "backend_failure" in result.output
    assert _PRIVATE not in result.output


@pytest.mark.parametrize("consent", [True, False])
def test_pause_cannot_be_bypassed_or_reuse_old_passing_evidence(consent):
    def backend(task, *, on_state, **kwargs):
        state = _begin(task, on_state)
        if task.current_step:
            return advance(state, status="SUCCESS")
        paused = advance(state, status="PAUSED", step=_step(task, 1))
        on_state(paused)
        if consent:
            return paused
        return advance(_begin(paused, on_state), status="SUCCESS", step=_step(task, 2))

    result = CliRunner().invoke(
        _app(_preview, replay_task=backend),
        ["run", "x", "--replay", "--interactive"],
        input="c\n",
    )
    assert result.exit_code == 1 and "SUCCESS" not in result.output


@pytest.mark.parametrize("command", ["run", "grounding"])
@pytest.mark.parametrize(
    "args",
    [
        ["first", _PRIVATE],
        ["first", "second", _PRIVATE, "--live-api"],
        ["first", "--", _PRIVATE],
        [_PRIVATE + "\udcff"],
        [_PRIVATE + "\ud800", "--live-api"],
    ],
)
def test_unquoted_or_invalid_text_is_rejected_without_echo_or_dispatch(command, args):
    calls = []

    def unexpected(*values, **kwargs):
        calls.append(values)

    app = _app(
        unexpected,
        live_api_task=unexpected,
        locate=unexpected,
        live_locate=unexpected,
    )
    result = CliRunner().invoke(app, [command, *args])
    assert result.exit_code == 2 and calls == []
    assert _PRIVATE not in result.output + str(result.exception)
    assert "参数" in result.output or "文本" in result.output


@pytest.mark.parametrize("flags", [["--execute"], ["--live-api", "--execute"]])
def test_extra_arguments_never_enable_desktop_backends(flags):
    calls = []

    def unexpected(*args, **kwargs):
        calls.append(args)

    app = _app(unexpected, execute_task=unexpected, live_execute_task=unexpected)
    result = CliRunner().invoke(app, ["run", "first", *flags, _PRIVATE])
    assert result.exit_code == 2 and calls == []
    assert "任务参数" in result.output and _PRIVATE not in result.output


def test_callback_cannot_report_success_separately_from_the_passing_step():
    def replay(task, *, on_state, **kwargs):
        state = _begin(task, on_state)
        passed = advance(state, status="RUNNING", step=_step(task, 1))
        on_state(passed)
        # The v1 schema alone permits a status-only SUCCESS.
        return TaskState.model_validate(passed.model_dump() | {"status": "SUCCESS"})

    result = CliRunner().invoke(
        _app(_preview, replay_task=replay), ["run", "x", "--replay"]
    )
    assert result.exit_code == 1 and "SUCCESS" not in result.output


def test_partial_pipe_input_expires_before_late_newline(monkeypatch):
    reader, writer = os.pipe()
    with os.fdopen(reader) as source, os.fdopen(writer, "wb", buffering=0) as sink:
        monkeypatch.setattr(sys, "stdin", source)
        sink.write(b"c")
        # Release a regressed blocking readline rather than hanging the suite.
        watchdog = Timer(0.22, sink.write, args=(b"\n",))
        watchdog.start()
        try:
            with pytest.raises(TimeoutError):
                run._continue_before(monotonic() + 0.05)
            assert watchdog.is_alive()
        finally:
            watchdog.cancel()
            watchdog.join()


def test_pipe_does_not_consume_next_resume_answer_or_accept_partial_eof(monkeypatch):
    reader, writer = os.pipe()
    with os.fdopen(reader) as source, os.fdopen(writer, "wb", buffering=0) as sink:
        monkeypatch.setattr(sys, "stdin", source)
        sink.write(b"c\nq\nc")
        assert run._continue_before(monotonic() + 0.2)
        assert not run._continue_before(monotonic() + 0.2)
        sink.close()
        assert not run._continue_before(monotonic() + 0.2)


def test_in_memory_answers_preserve_line_boundaries_and_deadline(monkeypatch):
    monkeypatch.setattr(sys, "stdin", StringIO(" C\r\nq\nc"))
    with pytest.raises(TimeoutError):
        run._continue_before(monotonic())
    assert run._continue_before(monotonic() + 1)
    assert not run._continue_before(monotonic() + 1)
    assert run._continue_before(monotonic() + 1)
