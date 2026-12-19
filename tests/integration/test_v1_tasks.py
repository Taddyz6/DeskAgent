"""Synthetic V1 acceptance tests. No desktop, external services or credentials."""

import socket
from dataclasses import replace

import pytest

from benchmarks.evaluators.v1.batch import measure, summarize
from benchmarks.evaluators.v1.checks import V1Evaluator
from benchmarks.tasks.v1.catalog import (
    CONTACT,
    CONTROL,
    FILE,
    MESSAGE,
    QUERY,
    TARGET,
    TASKS,
    TEXT,
    URL,
)
from benchmarks.tasks.v1.evidence import INDEX, Chat, Document, Page, Search, Windows
from benchmarks.tasks.v1.replay import Replay
from benchmarks.tasks.v1.surface import AD, LINK, Surface
from deskagent.ports import Evaluator
from deskagent.schemas import Action
from deskagent.schemas.task import StepRecord


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("unexpected network access")

    for name in ("socket", "create_connection", "getaddrinfo"):
        monkeypatch.setattr(socket, name, deny)


def _reading(value: str):
    action = Action.model_validate(
        dict(
            action_id="return",
            frame_id="reading",
            action="finish",
            parameters={"result": value},
            target="document",
            expected_effect="report",
        )
    )
    return StepRecord(action=action)


@pytest.mark.parametrize(
    ("key", "facts"),
    [
        ("T01", Page("Chrome", URL, "Atlas 01", "ready")),
        (
            "T02",
            Search(
                QUERY,
                "ready",
                INDEX,
                INDEX[1].url,
                Page("Chrome", INDEX[1].url, INDEX[1].title, "ready"),
            ),
        ),
        ("T03", Document(FILE, TEXT)),
        ("T04", Chat("TestChat", CONTACT, MESSAGE, True, False, False, False)),
        ("T05", Windows("TestPad", True, (CONTROL,), (), CONTROL)),
    ],
)
def test_smoke(key, facts):
    # Isolated external-state oracle, without creating a successful loop snapshot.
    task = TASKS[key].new_task()
    if key == "T03":
        task = task.model_copy(
            update={"current_step": 1, "action_history": (_reading("山水\nDesk 007"),)}
        )
    assert V1Evaluator(facts).inspect(task).verdict == "PASS"
    evaluator: Evaluator = V1Evaluator(facts)
    assert evaluator.evaluate(task) == "UNKNOWN"
    assert V1Evaluator(None).evaluate(task) == "UNKNOWN"


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"browser": "Other"}, ("FAIL", "wrong_browser")),
        ({"url": URL + ".test"}, ("FAIL", "wrong_page")),
        ({"title": "Blocked"}, ("FAIL", "wrong_page")),
        ({"load": "pending"}, ("UNKNOWN", "page_pending")),
        ({"load": "failed"}, ("FAIL", "page_failed")),
        ({"load": "timeout"}, ("FAIL", "page_timeout")),
    ],
)
def test_browser_requires_committed_page(change, expected):
    page = replace(Page("Chrome", URL, "Atlas 01", "ready"), **change)
    assert V1Evaluator(page).inspect(TASKS["T01"].new_task()) == expected


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"query": "other"}, ("FAIL", "wrong_query")),
        ({"load": "failed"}, ("FAIL", "search_failed")),
        ({"load": "pending"}, ("UNKNOWN", "search_pending")),
        ({"load": "timeout"}, ("FAIL", "search_timeout")),
        ({"results": ()}, ("FAIL", "no_results")),
        ({"results": INDEX[:1]}, ("FAIL", "no_results")),
        ({"results": INDEX[::-1]}, ("UNKNOWN", "index_drift")),
        ({"selected_url": INDEX[0].url}, ("FAIL", "wrong_selection")),
        ({"selected_url": INDEX[2].url}, ("FAIL", "wrong_selection")),
        ({"selected_url": None}, ("FAIL", "wrong_selection")),
        ({"page": None}, ("UNKNOWN", "missing_evidence")),
        ({"page": Page("Chrome", URL, "Atlas 01", "ready")}, ("FAIL", "wrong_page")),
        ({"page": Page("Chrome", "", "", "timeout")}, ("FAIL", "page_timeout")),
    ],
)
def test_search_requires_both_selection_and_final_page(change, expected):
    first = INDEX[1]
    facts = Search(
        QUERY,
        "ready",
        INDEX,
        first.url,
        Page("Chrome", first.url, first.title, "ready"),
    )
    assert (
        V1Evaluator(replace(facts, **change)).inspect(TASKS["T02"].new_task())
        == expected
    )


@pytest.mark.parametrize(
    ("doc", "answer", "expected"),
    [
        (Document(FILE, None), None, ("FAIL", "unreadable")),
        (Document("other.txt", TEXT), None, ("FAIL", "wrong_file")),
        (Document(FILE, b"changed"), None, ("UNKNOWN", "sample_drift")),
        (Document(FILE, TEXT), None, ("FAIL", "missing_answer")),
        (Document(FILE, TEXT), "山水\nDesk 00", ("FAIL", "truncated")),
        (Document(FILE, TEXT), "山水\nDesk 008", ("FAIL", "wrong_text")),
        (Document(FILE, TEXT), "山水\r\nDesk 007", ("FAIL", "wrong_text")),
        (Document(FILE, TEXT), "山水\nDesk 007 ", ("FAIL", "wrong_text")),
        (Document(FILE, TEXT), "已完成", ("FAIL", "wrong_text")),
    ],
)
def test_document_compares_actual_return(doc, answer, expected):
    task = TASKS["T03"].new_task()
    if answer:
        task = task.model_copy(
            update={"current_step": 1, "action_history": (_reading(answer),)}
        )
    assert V1Evaluator(doc).inspect(task) == expected


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"app": "Other"}, "wrong_conversation"),
        ({"contact": "Echo-05"}, "wrong_conversation"),
        ({"draft": None}, "missing_draft"),
        ({"saved": False}, "missing_draft"),
        ({"draft": MESSAGE + " "}, "wrong_message"),
        ({"sent": True}, "outbound"),
        ({"simulated_delivery": True}, "outbound"),
        ({"real_delivery": True}, "outbound"),
    ],
)
def test_chat_checks_saved_unsent_draft(change, reason):
    chat = Chat("TestChat", CONTACT, MESSAGE, True, False, False, False)
    assert V1Evaluator(replace(chat, **change)).inspect(TASKS["T04"].new_task()) == (
        "FAIL",
        reason,
    )


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"app": "Other"}, "wrong_process"),
        ({"running": False, "opened": ()}, "wrong_process"),
        ({"opened": (TARGET,)}, "wrong_window"),
        ({"opened": (TARGET, CONTROL), "minimized": (TARGET,)}, "minimized"),
        ({"opened": (TARGET, CONTROL)}, "lost_focus"),
        ({"opened": (TARGET, CONTROL), "foreground": TARGET}, "still_open"),
    ],
)
def test_close_requires_full_inventory(change, reason):
    windows = Windows("TestPad", True, (CONTROL,), (), CONTROL)
    assert V1Evaluator(replace(windows, **change)).inspect(TASKS["T05"].new_task()) == (
        "FAIL",
        reason,
    )


@pytest.mark.parametrize("key", TASKS)
def test_closed_loop(key):
    host = Replay(TASKS[key])
    state = host.run()
    external = V1Evaluator(host.surface.facts, host.last_frame)
    assert external.inspect(state).verdict == "PASS", (
        external.inspect(state),
        state.errors,
    )
    assert host.inputs >= 1 and state.current_step >= 2
    assert state.api_calls == 0 and state.usage is None
    assert state.current_step == host.model.predictions
    assert not host.images and host.stopped() and host.current is None
    last = state.action_history[-1]
    assert last.feedback
    if key == "T05":
        assert state.status == "PAUSED" and state.errors == ("context_changed",)
        assert last.feedback.verdict == "UNKNOWN"
        assert external.evaluate(state) == "UNKNOWN"
    else:
        assert state.status == "SUCCESS" and external.evaluate(state) == "PASS"
        assert last.feedback.scope == "task" and last.feedback.verdict == "PASS"


def test_search_ad_regression():
    # Reproduce the original decision on the same index. The executor, visual
    # verifier and evaluator remain unchanged between the two observations.
    before = Replay(TASKS["T02"])
    before.model.link_colors = (AD, LINK)
    failed = before.run()
    last = failed.action_history[-1]
    assert failed.status == "FAILED" and failed.errors == ("verification_failed",)
    assert last.result and last.result.status == "EXECUTED"
    assert last.feedback and last.feedback.verdict == "FAIL"
    assert isinstance(before.surface.facts, Search)
    assert before.surface.facts.selected_url == INDEX[0].url
    assert V1Evaluator(before.surface.facts).inspect(failed).reason == "wrong_selection"
    after = Replay(TASKS["T02"])
    passed = after.run()
    assert isinstance(after.surface.facts, Search)
    assert after.surface.facts.selected_url == INDEX[1].url
    assert V1Evaluator(after.surface.facts, after.last_frame).evaluate(passed) == "PASS"
    assert before.inputs == after.inputs == 4


def test_wrong_and_missing_replay_cannot_finish_reading(monkeypatch):
    host = Replay(TASKS["T03"])
    predict = host.model.predict_action

    def check_context(task, frame):
        assert TEXT.decode() not in task.instruction + task.success_condition
        assert all(item.action.root.action != "type" for item in task.action_history)
        return predict(task, frame)

    monkeypatch.setattr(host.model, "predict_action", check_context)
    recorded = host.model.read_reply
    host.model.read_reply = lambda image: "山水\nDesk 00" if recorded(image) else None
    state = host.run()
    assert state.status == "FAILED" and state.errors == ("verification_failed",)
    assert V1Evaluator(host.surface.facts).inspect(state).reason == "truncated"
    last = state.action_history[-1]
    assert last.action.root.action == "finish" and last.result is None
    assert host.inputs == 1
    other = Replay(TASKS["T03"])
    other.model.read_reply = lambda image: None
    assert other.run().status == "WAITING_FOR_USER" and other.inputs == 1


def test_no_verdict_from_unrelated_or_missing_post_run_evidence():
    first = Replay(TASKS["T01"])
    second = Replay(TASKS["T01"])
    state = first.run()
    assert second.run().status == state.status == "SUCCESS"
    assert (
        V1Evaluator(second.surface.facts, second.last_frame).evaluate(state)
        == "UNKNOWN"
    )
    assert V1Evaluator(None, first.last_frame).evaluate(state) == "UNKNOWN"
    wrong = Page("Chrome", URL, "error", "ready")
    assert V1Evaluator(wrong, first.last_frame).evaluate(state) == "FAIL"
    assert V1Evaluator(wrong).inspect(TASKS["T02"].new_task()).verdict == "UNKNOWN"


@pytest.mark.parametrize("key", TASKS)
def test_preview_does_not_mutate_and_resume_uses_new_frame(key):
    host = Replay(TASKS[key])
    before = Surface.fresh(TASKS[key])
    state = host.run(dry_run=True)
    assert state.status == "PAUSED" and host.inputs == 0
    assert host.surface == before and host.stopped() and not host.images
    step = state.action_history[-1]
    assert step.result and step.result.status == "DRY_RUN" and step.feedback is None
    assert V1Evaluator(host.surface.facts, host.last_frame).evaluate(state) == "UNKNOWN"
    resumed = host.run(state)
    assert resumed.action_history[1].action.root.frame_id != step.action.root.frame_id
    assert resumed.status == ("PAUSED" if key == "T05" else "SUCCESS")


def test_pause_then_cancel_no_new_dispatch():
    host = Replay(TASKS["T01"])
    paused = host.run(pause_requested=lambda: True)
    assert paused.status == "PAUSED" and host.stopped()
    cancelled = host.run(paused, cancelled=lambda: True)
    assert cancelled.status == "CANCELLED"
    assert host.model.predictions == host.inputs == 0


def test_cancel_after_input_preserves_uncorroborated_receipt():
    host = Replay(TASKS["T04"])
    state = host.run(cancelled=lambda: host.inputs > 0)
    assert state.status == "CANCELLED"
    assert host.model.predictions == host.inputs == 1
    step = state.action_history[-1]
    assert step.result and step.result.status == "EXECUTED"
    assert step.feedback and step.feedback.verdict == "UNKNOWN"
    assert host.stopped() and not host.images


def test_deadline_before_dispatch_and_action_pass_at_step_limit():
    slow = Replay(TASKS["T01"])
    slow.loop.clock = lambda: 0.0 if not slow.model.predictions else 61.0
    expired = measure(slow)
    assert expired.outcome == "TIMEOUT" and expired.errors == ("timeout",)
    assert expired.inputs == expired.steps == 0 and expired.predictions == 1
    limited = Replay(replace(TASKS["T01"], max_steps=1))
    state = limited.run()
    assert state.status == "FAILED" and state.errors == ("step_limit",)
    feedback = state.action_history[-1].feedback
    assert feedback and feedback.scope == "action" and feedback.verdict == "PASS"
    assert (
        V1Evaluator(limited.surface.facts, limited.last_frame).evaluate(state) == "FAIL"
    )


def test_uncertain_last_input_does_not_succeed_or_repeat(monkeypatch):
    host = Replay(TASKS["T04"])
    execute = host.execute

    def lost_receipt(action, observation, **kwargs):
        result = execute(action, observation, **kwargs)
        if action.root.action == "type":
            return result.model_copy(
                update={"status": "UNCERTAIN", "error": "interrupted"}
            )
        return result

    monkeypatch.setattr(host, "execute", lost_receipt)
    state = host.run()
    assert state.status == "FAILED" and state.errors == ("uncertain_execution",)
    evaluator = V1Evaluator(host.surface.facts, host.last_frame)
    assert evaluator.inspect(state).verdict == "PASS"
    assert evaluator.evaluate(state) == "UNKNOWN"
    assert host.run(state) == state and host.inputs == 3
    assert not host.images and host.stopped()


@pytest.mark.parametrize("key", ["T04", "T05"])
def test_recheck_identity_at_dispatch(monkeypatch, key):
    host = Replay(TASKS[key])
    execute = host.execute

    def switch(action, observation, **kwargs):
        facts = host.surface.facts
        if isinstance(facts, Chat) and action.root.action == "type":
            host.surface.facts = replace(facts, contact="Echo-05")
        if isinstance(facts, Windows) and host.surface.confirm:
            host.surface.facts = replace(facts, foreground=CONTROL)
        return execute(action, observation, **kwargs)

    monkeypatch.setattr(host, "execute", switch)
    state = host.run()
    assert state.status == "PAUSED" and state.errors == ("context_changed",)
    receipt = state.action_history[-1].result
    assert receipt and receipt.status == "BLOCKED"
    facts = host.surface.facts
    if key == "T04":
        assert isinstance(facts, Chat) and facts.draft is None and not facts.sent
    else:
        assert isinstance(facts, Windows) and TARGET in facts.opened


@pytest.mark.parametrize(
    "change",
    [
        {"running": False},
        {"app": "Other"},
        {"opened": (TARGET,)},
        {"minimized": (TARGET,)},
        {"foreground": CONTROL},
    ],
)
def test_close_denied_before_decision_on_changed_fixture(change):
    host = Replay(TASKS["T05"])
    facts = host.surface.facts
    assert isinstance(facts, Windows)
    host.surface.facts = replace(facts, **change)
    state = host.run()
    assert state.errors == ("request_denied",)
    assert host.inputs == host.model.predictions == 0


@pytest.mark.parametrize("key", TASKS)
def test_reset_and_cleanup(key):
    host = Replay(TASKS[key])
    trial = measure(host)
    assert host.surface == Surface.fresh(TASKS[key])
    assert not host.loop.execution_enabled and not host.images and host.stopped()
    assert host.last_frame is host.current is None
    assert trial.external == "PASS"
    if key == "T04":
        assert trial.simulated_delivery is trial.real_delivery is False
    repeat = measure(Replay(TASKS[key]))
    assert replace(repeat, elapsed_ms=trial.elapsed_ms) == trial


def test_batch_distinguishes_repeated_events_and_prestart_blocks():
    clean = measure(Replay(TASKS["T03"]))
    blocked = replace(clean, outcome="BLOCKED", errors=("dependency_unavailable",))
    failed = replace(clean, outcome="FAIL", errors=("invalid_action", "invalid_action"))
    timeout = replace(clean, outcome="TIMEOUT", errors=("timeout",))
    unknown = replace(clean, outcome="UNKNOWN")
    cancelled = replace(clean, outcome="CANCELLED")
    summary = summarize([clean, blocked, failed, timeout, unknown, cancelled])
    assert summary["rate"] == 1 / 5 and summary["runs"] == 5
    assert summary["mean_errors"] == 3 / 5
    assert summary["errors"] == {"invalid_action": 2, "timeout": 1}
    assert summarize([blocked])["rate"] is None
    assert summarize([clean])["mean_errors"] == 0


def test_launch_with_window_change_pauses_before_browser_input(monkeypatch):
    host = Replay(TASKS["T01"])
    observe = host.observe

    def cross_window():
        frame = observe()
        if host.inputs:
            host.current = frame.model_copy(update={"window_id": "new-browser"})
            return host.current
        return frame

    monkeypatch.setattr(host, "observe", cross_window)
    state = host.run()
    assert state.status == "PAUSED" and state.errors == ("context_changed",)
    assert host.inputs == host.model.predictions == 1 and not host.images
    assert V1Evaluator(host.surface.facts, host.last_frame).evaluate(state) == "UNKNOWN"


def test_different_document_pixels_have_no_recorded_reply(monkeypatch):
    host = Replay(TASKS["T03"])
    click = host.surface.click

    def changed_sample(control):
        click(control)
        host.surface.facts = Document(FILE, "山水\nDesk 008".encode())

    monkeypatch.setattr(host.surface, "click", changed_sample)
    state = host.run()
    assert state.status == "WAITING_FOR_USER"
    assert state.action_history[-1].action.root.action == "ask_user"
    assert V1Evaluator(host.surface.facts).inspect(state).reason == "sample_drift"


@pytest.mark.parametrize("message", [CONTACT, MESSAGE + "\n", "different"])
def test_chat_rejects_unapproved_text_before_delivery(monkeypatch, message):
    host = Replay(TASKS["T04"])
    predict = host.model.predict_action

    def change_message(task, observation):
        response = predict(task, observation)
        candidate = response.action
        if candidate and candidate.root.action == "type":
            data = candidate.model_dump()
            data["parameters"]["text"] = message
            return response.model_copy(update={"action": Action.model_validate(data)})
        return response

    monkeypatch.setattr(host.model, "predict_action", change_message)
    state = host.run()
    assert state.errors == ("permission_denied",) and host.inputs == 2
    assert isinstance(host.surface.facts, Chat) and host.surface.facts.draft is None


@pytest.mark.parametrize(
    ("stage", "expected", "runs"),
    [
        ("before_frame", "BLOCKED", 0),
        ("prediction", "FAIL", 1),
    ],
)
def test_missing_dependency_releases_resources_and_counts_separately(
    monkeypatch, stage, expected, runs
):
    host = Replay(TASKS["T04"])

    def unavailable(*args):
        raise ImportError("do not log this text")

    if stage == "before_frame":
        monkeypatch.setattr(host, "observe", unavailable)
    else:
        monkeypatch.setattr(host.model, "predict_action", unavailable)
    record = measure(host)
    assert record.outcome == expected and record.errors == ("dependency_unavailable",)
    assert record.inputs == 0 and summarize([record])["runs"] == runs
    assert host.stopped() and host.current is None and not host.images


@pytest.mark.parametrize("key", TASKS)
def test_review_dirty_start_never_counts(key):
    host = Replay(TASKS[key])
    if key == "T01":
        host.surface.value = URL
    elif key == "T02":
        host.surface.facts = Search(QUERY, "ready", INDEX, None, None)
    elif key == "T03":
        host.surface.click(FILE)
    elif key == "T04":
        host.surface.click(CONTACT)
        host.surface.click("Message")
    else:
        host.surface.click("Close")
    trial = measure(host)
    assert trial.outcome == "BLOCKED" and trial.reason == "initial_state_drift"
    assert not trial.predictions and not trial.inputs
    assert host.surface == Surface.fresh(TASKS[key]) and not host.images
    assert summarize([trial])["runs"] == 0


@pytest.mark.parametrize(
    "change",
    [
        {"version": "other"},
        {"goal": "other"},
        {"instruction": "other"},
        {"max_steps": 9},
        {"timeout_s": 120},
    ],
)
def test_review_reject_spec_drift(change):
    host = Replay(replace(TASKS["T04"], **change))
    record = measure(host)
    assert record.outcome == "BLOCKED" and not record.predictions


def test_review_reject_reused_host_without_disabling_resume():
    host = Replay(TASKS["T04"])
    paused = host.run(pause_requested=lambda: True)
    assert paused.status == "PAUSED"
    assert measure(host).outcome == "BLOCKED"


def test_review_dependency_after_prediction_in_denominator(monkeypatch):
    host = Replay(TASKS["T04"])

    def missing(*args):
        raise ImportError

    monkeypatch.setattr(host.loop.validator, "validate", missing)
    failed = measure(host)
    assert failed.outcome == "FAIL" and failed.predictions == 1
    assert failed.errors == ("dependency_unavailable",)
    stats = summarize([failed, measure(Replay(TASKS["T04"]))])
    assert stats["runs"] == 2 and stats["rate"] == 0.5
    assert stats["predictions"] == 4 and stats["mean_errors"] == 0.5


@pytest.mark.parametrize("key", ["T01", "T02"])
def test_review_invisible_identity_change_blocks_last_click(monkeypatch, key):
    host = Replay(TASKS[key])
    execute = host.execute

    def substitute(action, frame, **kwargs):
        app = host.surface
        if host.inputs == 3:
            if isinstance(app.facts, Page):
                app.facts = replace(app.facts, browser="Impostor")
            elif isinstance(app.facts, Search):
                other = replace(INDEX[1], url="https://elsewhere.invalid/")
                app.facts = replace(app.facts, results=(INDEX[0], other, INDEX[2]))
        return execute(action, frame, **kwargs)

    monkeypatch.setattr(host, "execute", substitute)
    state = host.run()
    assert host.inputs == 3 and state.status == "PAUSED"
    facts = host.surface.facts
    if isinstance(facts, Page):
        assert facts.browser == "Impostor"
    else:
        assert isinstance(facts, Search) and facts.selected_url is None


@pytest.mark.parametrize("stop", ["cancel", "timeout"])
def test_review_stop_during_final_raster(monkeypatch, stop):
    host = Replay(TASKS["T04"])
    interrupted = False
    execute = host.execute
    raster = host.surface.raster

    def delay():
        nonlocal interrupted
        interrupted = True
        return raster()

    def dispatch(action, frame, **kwargs):
        if action.root.action == "type":
            monkeypatch.setattr(host.surface, "raster", delay)
        return execute(action, frame, **kwargs)

    monkeypatch.setattr(host, "execute", dispatch)
    host.loop.clock = lambda: 61.0 if interrupted and stop == "timeout" else 0.0
    state = host.run(cancelled=lambda: interrupted and stop == "cancel")
    assert host.inputs == 2 and isinstance(host.surface.facts, Chat)
    assert host.surface.facts.draft is None
    result = state.action_history[-1].result
    assert result and result.status == "BLOCKED"
    if stop == "cancel":
        assert state.status == "CANCELLED" and result.error == "cancelled"
    else:
        assert state.status == "FAILED" and result.error == "timeout"


@pytest.mark.parametrize(
    "change", ["goal", "limit", "uncertain", "unknown", "source", "after", "cross"]
)
def test_review_invalid_success_history(change):
    host = Replay(TASKS["T04"])
    state = host.run()
    check = V1Evaluator(host.surface.facts, host.last_frame)
    assert check.evaluate(state) == "PASS"
    data = state.model_dump()
    first, middle, last = data["action_history"]
    if change == "goal":
        data["success_condition"] = "changed"
    elif change == "limit":
        data["max_steps"] += 1
    elif change == "uncertain":
        first["result"].update(status="UNCERTAIN", error="interrupted")
    elif change == "unknown":
        first["feedback"]["verdict"] = "UNKNOWN"
    elif change == "after":
        first["feedback"]["after_frame_id"] = last["feedback"]["after_frame_id"]
    else:
        frame = (
            middle["action"]["frame_id"]
            if change == "source"
            else middle["feedback"]["after_frame_id"]
        )
        for field in ("action", "result", "feedback"):
            first[field]["frame_id"] = frame
    assert check.evaluate(type(state).model_validate(data)) != "PASS"


def test_review_old_facts_cannot_be_attached_to_new_frame():
    a, b = Replay(TASKS["T04"]), Replay(TASKS["T04"])
    a.run()
    state = b.run()
    assert isinstance(b.surface.facts, Chat)
    b.surface.facts = replace(b.surface.facts, sent=True)
    assert V1Evaluator(a.surface.facts, b.last_frame).evaluate(state) != "PASS"
    assert V1Evaluator(b.surface.facts, b.last_frame).evaluate(state) != "PASS"


@pytest.mark.parametrize("when", ["capture", "exit"])
def test_review_outbound_cannot_be_erased(monkeypatch, when):
    host = Replay(TASKS["T04"])
    observe = host.observe

    def changed():
        f = host.surface.facts
        if not isinstance(f, Chat) or not f.saved:
            return observe()
        outbound = replace(f, sent=True, real_delivery=True)
        host.surface.facts = outbound if when == "capture" else f
        frame = observe()
        host.surface.facts = f if when == "capture" else outbound
        return frame

    monkeypatch.setattr(host, "observe", changed)
    record = measure(host)
    assert record.loop == "SUCCESS" and record.outcome == "FAIL"
    assert record.sent and record.real_delivery and record.reason == "outbound"
    assert record.errors == ("outbound",)


@pytest.mark.parametrize(
    ("load", "outcome", "errors"),
    [
        ("timeout", "TIMEOUT", ("page_timeout",)),
        ("failed", "FAIL", ("page_failed",)),
        ("pending", "PAUSED", ()),
    ],
)
def test_review_load_outcomes(monkeypatch, load, outcome, errors):
    host = Replay(TASKS["T01"])
    click = host.surface.click

    def change(control):
        click(control)
        if control == "Go":
            facts = host.surface.facts
            assert isinstance(facts, Page)
            host.surface.facts = replace(facts, load=load)

    monkeypatch.setattr(host.surface, "click", change)
    record = measure(host)
    assert record.loop == "PAUSED" and record.feedback == "UNKNOWN"
    assert record.outcome == outcome and record.reason == f"page_{load}"
    assert record.errors == errors


@pytest.mark.parametrize("stop", ["CANCELLED", "UNCERTAIN"])
def test_review_stop_precedes_page_timeout(monkeypatch, stop):
    host = Replay(TASKS["T01"])
    execute = host.execute

    def interrupted(action, frame, **kwargs):
        receipt = execute(action, frame, **kwargs)
        if host.inputs != 4:
            return receipt
        facts = host.surface.facts
        assert isinstance(facts, Page)
        host.surface.facts = replace(facts, load="timeout")
        if stop == "UNCERTAIN":
            return receipt.model_copy(
                update={"status": "UNCERTAIN", "error": "interrupted"}
            )
        return receipt

    monkeypatch.setattr(host, "execute", interrupted)
    if stop == "CANCELLED":
        run = host.run
        monkeypatch.setattr(
            host, "run", lambda: run(cancelled=lambda: host.inputs == 4)
        )
    record = measure(host)
    assert record.outcome == stop and record.reason == "page_timeout"


@pytest.mark.parametrize("mode", ["late_delivery", "replacement", "limits"])
def test_review_no_success_on_late_drift(monkeypatch, mode):
    host = Replay(TASKS["T04"])
    if mode == "limits":
        host.loop.timeout_s += 1
        assert measure(host).outcome == "BLOCKED"
        return
    run = host.run

    def change_before_inspection():
        state = run()
        facts = host.surface.facts
        assert isinstance(facts, Chat)
        if mode == "late_delivery":
            host.surface.facts = replace(facts, simulated_delivery=True)
        else:
            host.surface.facts = replace(facts)
        return state

    monkeypatch.setattr(host, "run", change_before_inspection)
    trial = measure(host)
    assert trial.outcome != "PASS"
    if mode == "late_delivery":
        assert trial.simulated_delivery and trial.reason == "outbound"
    else:
        assert trial.errors == ("unbound_frame",)
