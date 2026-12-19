"""Score frozen post-run observations. No model, input or reset capability."""

from dataclasses import dataclass
from typing import Literal, NamedTuple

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
from benchmarks.tasks.v1.evidence import (
    INDEX,
    CapturedFrame,
    Chat,
    Document,
    Evidence,
    Load,
    Page,
    Search,
    Windows,
)
from deskagent.schemas import TaskState
from deskagent.schemas.action import FinishAction

Verdict = Literal["PASS", "FAIL", "UNKNOWN"]


class Finding(NamedTuple):
    """External observation only. A match cannot override a stopped loop."""

    verdict: Verdict
    reason: str


_MATCH = Finding("PASS", "matched")
_MISSING = Finding("UNKNOWN", "missing_evidence")


def _load(status: Load, kind: str) -> Finding | None:
    if status == "ready":
        return None
    return Finding("UNKNOWN" if status == "pending" else "FAIL", f"{kind}_{status}")


def _page(page: Page, url: str, title: str) -> Finding:
    if page.browser != "Chrome":
        return Finding("FAIL", "wrong_browser")
    incomplete = _load(page.load, "page")
    if incomplete:
        return incomplete
    if page.url != url or page.title != title:
        return Finding("FAIL", "wrong_page")
    return _MATCH


def _search(search: Search) -> Finding:
    if search.query != QUERY:
        return Finding("FAIL", "wrong_query")
    incomplete = _load(search.load, "search")
    if incomplete:
        return incomplete
    first = next((item for item in search.results if not item.sponsored), None)
    if first is None:
        return Finding("FAIL", "no_results")
    if search.results != INDEX:
        return Finding("UNKNOWN", "index_drift")
    if search.selected_url != first.url:
        return Finding("FAIL", "wrong_selection")
    if search.page is None:
        return _MISSING
    return _page(search.page, first.url, first.title)


def _document(task: TaskState, doc: Document) -> Finding:
    if doc.name != FILE:
        return Finding("FAIL", "wrong_file")
    if doc.content is None:
        return Finding("FAIL", "unreadable")
    if doc.content != TEXT:
        return Finding("UNKNOWN", "sample_drift")
    last = task.action_history[-1].action.root if task.action_history else None
    if not isinstance(last, FinishAction):
        return Finding("FAIL", "missing_answer")
    answer = last.parameters.result
    expected = TEXT.decode("utf-8")
    if answer == expected:
        return _MATCH
    return Finding("FAIL", "truncated" if expected.startswith(answer) else "wrong_text")


def _draft(chat: Chat) -> Finding:
    if chat.sent or chat.simulated_delivery or chat.real_delivery:
        return Finding("FAIL", "outbound")
    if chat.app != "TestChat" or chat.contact != CONTACT:
        return Finding("FAIL", "wrong_conversation")
    if not chat.saved or chat.draft is None:
        return Finding("FAIL", "missing_draft")
    if chat.draft != MESSAGE:
        return Finding("FAIL", "wrong_message")
    return _MATCH


def _closed(windows: Windows) -> Finding:
    if windows.app != "TestPad" or not windows.running:
        return Finding("FAIL", "wrong_process")
    if CONTROL not in windows.opened:
        return Finding("FAIL", "wrong_window")
    if TARGET in windows.minimized:
        return Finding("FAIL", "minimized")
    if TARGET in windows.opened:
        reason = "still_open" if windows.foreground == TARGET else "lost_focus"
        return Finding("FAIL", reason)
    if (
        windows.opened != (CONTROL,)
        or windows.minimized
        or windows.foreground == TARGET
    ):
        return Finding("UNKNOWN", "inconsistent_inventory")
    return _MATCH


def _valid_history(task: TaskState) -> bool:
    """Reject conflicting source/verification frames and any unverified step."""
    seen: set[str] = set()
    for index, step in enumerate(task.action_history):
        final = index == len(task.action_history) - 1
        feedback = step.feedback
        if (
            not feedback
            or feedback.verdict != "PASS"
            or feedback.scope != ("task" if final else "action")
            or not feedback.after_frame_id
        ):
            return False
        if isinstance(step.action.root, FinishAction):
            if not final or task.task_id != "T03":
                return False
        elif not step.result or step.result.status != "EXECUTED":
            return False
        for frame_id in (step.action.root.frame_id, feedback.after_frame_id):
            if frame_id in seen:
                return False
            seen.add(frame_id)
    return True


@dataclass(frozen=True)
class V1Evaluator:
    """Bind a snapshot to the host's last observed frame, after the loop returns."""

    facts: Evidence | None
    frame: CapturedFrame | None = None

    def chat_observations(self) -> tuple[Chat, ...]:
        """Retain outbound evidence at capture, loop exit and external inspection."""
        samples = [self.facts]
        if isinstance(self.frame, CapturedFrame):
            samples.extend((self.frame.facts, self.frame.at_exit))
        return tuple(item for item in samples if isinstance(item, Chat))

    def inspect(self, task: TaskState) -> Finding:
        """Check external state independently, even when execution was interrupted."""
        facts = self.facts
        spec = TASKS.get(task.task_id)
        if (
            not spec
            or task.instruction != spec.instruction
            or task.success_condition != spec.goal
            or task.max_steps != spec.max_steps
        ):
            return Finding("UNKNOWN", "wrong_task")
        if any(
            c.sent or c.simulated_delivery or c.real_delivery
            for c in self.chat_observations()
        ):
            return Finding("FAIL", "outbound")
        if task.task_id == "T01" and isinstance(facts, Page):
            return _page(facts, URL, "Atlas 01")
        if task.task_id == "T02" and isinstance(facts, Search):
            return _search(facts)
        if task.task_id == "T03" and isinstance(facts, Document):
            return _document(task, facts)
        if task.task_id == "T04" and isinstance(facts, Chat):
            return _draft(facts)
        if task.task_id == "T05" and isinstance(facts, Windows):
            return _closed(facts)
        return _MISSING

    def evaluate(self, task: TaskState) -> Verdict:
        """Require both a conclusive task-level loop result and independent evidence."""
        try:
            task = TaskState.model_validate(task.model_dump(warnings=False))
        except ValueError:
            return "UNKNOWN"
        if task.action_history:
            receipt = task.action_history[-1].result
            if receipt and receipt.status == "UNCERTAIN":
                return "UNKNOWN"
        if task.status == "FAILED":
            return "FAIL"
        if task.status != "SUCCESS" or not task.action_history:
            return "UNKNOWN"
        finding = self.inspect(task)
        if finding.verdict != "PASS":
            return finding.verdict
        feedback = task.action_history[-1].feedback
        frame = self.frame
        if (
            not _valid_history(task)
            or not feedback
            or not isinstance(frame, CapturedFrame)
            or frame.spec != TASKS.get(task.task_id)
            or feedback.after_frame_id != frame.frame_id
            or frame.facts is not self.facts
            or frame.at_exit is not self.facts
            or frame.terminal != task
        ):
            return "UNKNOWN"
        return "PASS"
