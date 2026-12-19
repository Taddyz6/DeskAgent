"""Exercise both Phase 3 implementations together using only in-memory devices."""

import json
import socket
from io import StringIO

import pytest
import typer
from typer.testing import CliRunner

from deskagent.agent.state import advance
from deskagent.cli import app
from deskagent.commands.run import register_run
from deskagent.feedback.verifier import VisualVerifier
from tests.integration.test_react_loop import Replay, bind_gateway, task


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("unexpected network access")

    for name in ("socket", "create_connection", "getaddrinfo"):
        monkeypatch.setattr(socket, name, deny)


def _host(*actions):
    host = Replay(*actions)
    host.loop.advance = advance
    return host


def _cli(host, *, interactive=False):
    output = StringIO()
    commands = typer.Typer()

    @commands.callback()
    def root():
        """Group the injected runner like the installed entry point."""

    def drive(state, *, cancelled, **options):
        # The synthetic transport can also withdraw consent during a send.
        return host.loop.run_task(
            state, cancelled=lambda: host.cancel or cancelled(), **options
        )

    register_run(
        commands,
        run_task=drive,
        replay_task=drive,
        log_stream=output,
    )
    args = ["run", task().instruction, "--replay"]
    if interactive:
        args.append("--interactive")
    result = CliRunner().invoke(commands, args, input="c\n" if interactive else "")
    return result, [json.loads(line) for line in output.getvalue().splitlines()]


def test_slow_ask_user_settles_dispatch_without_accepting_stale_action(monkeypatch):
    host = _host("ask_user")
    predict = host.predict_action

    def delayed(*args):
        response = predict(*args)
        host.ledger += (None,)
        host.source = None
        return response

    monkeypatch.setattr(host, "predict_action", delayed)
    result, log = _cli(host)
    assert result.exit_code == 3
    assert log[-1]["status"] == "PAUSED" and log[-1]["step_id"] == 0
    assert log[-1]["error"] == "context_changed"
    assert log[-1]["simulated_api_calls"] == 1
    assert not host.deliveries and not host.held


def test_feedback_fault_retains_gateway_attempts_receipt_and_unknown():
    host = _host()
    budget = bind_gateway(host, "retry")

    def broken(*args):
        raise TypeError("private text")

    host.loop.verifier = VisualVerifier(goal=broken)
    result, log = _cli(host)
    assert result.exit_code == 1 and log[-1]["status"] == "FAILED"
    assert log[-1]["simulated_api_calls"] == budget.attempts == 2
    assert log[-1]["retry_count"] == 1 and log[-1]["input_tokens"] is None
    assert log[-1]["api_calls"] == log[-1]["inputs"] == 0
    assert log[-1]["replayed"] == len(host.deliveries) == 1
    assert log[-1]["feedback"] == "UNKNOWN" and log[-1]["error"] == "adapter_error"
    assert "private text" not in result.output + str(log)


def test_wait_releases_session_and_reenters_on_a_different_frame():
    host = _host("ask_user", "click")
    host.tiles["image-3"] = (255, 255)
    result, log = _cli(host, interactive=True)
    assert result.exit_code == 0
    assert [e["status"] for e in log] == [
        "RUNNING",
        "WAITING_FOR_USER",
        "RUNNING",
        "SUCCESS",
    ]
    assert log[1]["replayed"] == 0 and log[-1]["replayed"] == 1
    assert log[1]["frame_id"] != log[-1]["frame_id"] != log[-1]["after_frame_id"]
    assert host.events.count("release") == 2
    assert host.deliveries[0].root.frame_id == "frame-2"


def test_confirmation_rechecks_frame_and_keeps_the_same_gateway_budget(monkeypatch):
    host = _host()
    budget = bind_gateway(host, "ok")
    host.tiles["image-3"] = (255, 255)
    reviews = []

    def confirm_once(task, action, frame):
        reviews.append((task.current_step, frame.frame_id))
        return "CONFIRM" if len(reviews) == 1 else "ALLOW"

    monkeypatch.setattr(host, "review", confirm_once)
    result, log = _cli(host, interactive=True)
    assert result.exit_code == 0
    assert reviews == [(0, "frame-1"), (1, "frame-2")]
    assert [entry["simulated_api_calls"] for entry in log] == [0, 1, 1, 2]
    assert log[1]["replayed"] == log[2]["replayed"] == 0
    assert log[-1]["simulated_api_calls"] == budget.attempts == 2
    assert [a.root.frame_id for a in host.deliveries] == ["frame-2"]


def test_pause_cannot_reactivate_a_previous_decision(monkeypatch):
    host = _host("click", "click")
    predict = host.predict_action
    responses = []

    def keep_first(task, observation):
        if not responses:
            responses.append(predict(task, observation))
            host.source = None
        return responses[0]

    monkeypatch.setattr(host, "predict_action", keep_first)
    result, log = _cli(host, interactive=True)
    assert result.exit_code == 1 and not host.deliveries
    assert log[1]["status"] == "PAUSED" and log[1]["error"] == "context_changed"
    assert log[-1]["status"] == "FAILED" and log[-1]["error"] == "response_mismatch"
    assert len(host.frames) == 2 and host.stopped()


def test_unverified_finish_never_executes_or_succeeds():
    host = _host("finish")
    result, log = _cli(host)
    assert result.exit_code == 3
    assert not host.deliveries and log[-1]["status"] == "PAUSED"
    assert log[-1]["feedback"] == "UNKNOWN"


@pytest.mark.parametrize("mode,code,calls", [("cancel", 130, 1), ("empty", 1, 0)])
def test_cancellation_or_exhausted_budget_stops_before_input(mode, code, calls):
    host = _host()
    budget = bind_gateway(host, mode)
    result, log = _cli(host)
    assert result.exit_code == code
    assert log[-1]["simulated_api_calls"] == budget.attempts == calls
    assert not host.deliveries and host.stopped()


def test_limit_reached_during_wait_rejects_resume_without_dispatch():
    host = _host("ask_user", "click")
    waiting = host.run(task(max_steps=1))
    resumed = host.run(waiting)
    assert resumed.status == "FAILED" and resumed.errors[-1] == "step_limit"
    assert len(host.frames) == 1 and not host.deliveries


def test_uncertain_snapshot_rejects_even_a_new_runner():
    first = _host("click")
    first.result = "UNCERTAIN"
    paused = first.run().model_copy(update={"status": "PAUSED"})
    fresh = _host("click")
    result = fresh.run(paused)
    assert result.status == "FAILED" and result.errors[-1] == "uncertain_execution"
    assert not fresh.events


def test_root_preview_replay_and_preview_have_independent_sessions():
    runner = CliRunner()
    for replay in (False, True, False):
        args = ["demo", "--replay"] if replay else ["private-example"]
        result = runner.invoke(app, ["run", *args])
        assert result.exit_code == 0, result.output
        assert "private-example" not in result.output
        assert "真实输入 0" in result.output and "API 调用 0" in result.output
        if replay:
            assert "回放执行 2" in result.output and "模拟调用 2" in result.output
            assert "action PASS" in result.output and "task PASS" in result.output
            assert "SUCCESS" in result.output
        else:
            assert "DRY_RUN" in result.output and "PAUSED" in result.output
            assert "模拟调用 1" in result.output and "PASS" not in result.output


def test_root_demo_has_real_step_limit_and_no_general_task_success():
    runner = CliRunner()
    limited = runner.invoke(app, ["run", "demo", "--replay", "--max-steps", "1"])
    assert limited.exit_code == 1 and "回放执行 1" in limited.output
    assert "step_limit" in limited.output and "SUCCESS" not in limited.output
    unknown = runner.invoke(app, ["run", "private-example", "--replay"])
    assert unknown.exit_code != 0 and "SUCCESS" not in unknown.output
    assert "private-example" not in unknown.output and "模拟调用 0" in unknown.output


def test_root_grounding_on_synthetic_frame_only():
    runner = CliRunner()
    result = runner.invoke(app, ["grounding", "蓝色方块"])
    assert result.exit_code == 0 and "(32.0, 32.0)" in result.output
    miss = runner.invoke(app, ["grounding", "private-example"])
    assert miss.exit_code == 1 and "private-example" not in miss.output


@pytest.mark.parametrize(
    "args",
    [
        ["run", "demo", "--live-api"],
        ["run", "demo", "--execute"],
        ["run", "demo", "--live-api", "--execute"],
        ["grounding", "蓝色方块", "--live-api"],
    ],
)
def test_root_has_no_live_backends(args):
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2 and "拒绝" in result.output
    assert "步骤" not in result.output
