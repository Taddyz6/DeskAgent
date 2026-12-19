"""Validate one task transition at a time, without performing any I/O."""

from deskagent.schemas import TaskState
from deskagent.schemas.task import StepRecord, TokenUsage

HISTORY_WINDOW = 6

_TRANSITIONS = {
    "PENDING": {"RUNNING", "PAUSED", "FAILED", "CANCELLED"},
    "RUNNING": {
        "RUNNING",
        "PAUSED",
        "WAITING_FOR_USER",
        "SUCCESS",
        "FAILED",
        "CANCELLED",
    },
    "PAUSED": {"RUNNING", "FAILED", "CANCELLED"},
    "WAITING_FOR_USER": {"RUNNING", "FAILED", "CANCELLED"},
}

# Identifier in v1 permits arbitrary non-space strings, including private paths.
ERROR_CODES = frozenset(
    {
        "invalid_action",
        "invalid_request",
        "invalid_response",
        "invalid_observation",
        "invalid_feedback",
        "invalid_result",
        "invalid_state",
        "adapter_error",
        "dependency_unavailable",
        "request_denied",
        "response_mismatch",
        "feedback_mismatch",
        "model_error",
        "observation_error",
        "verification_failed",
        "verification_unknown",
        "execution_failed",
        "execution_uncertain",
        "execution_blocked",
        "execution_disabled",
        "uncertain_execution",
        "uncertain",
        "backend_failure",
        "timeout",
        "task_timeout",
        "connection_error",
        "transport_error",
        "budget_exhausted",
        "usage_exceeded",
        "api_limit",
        "step_limit",
        "max_steps",
        "disabled",
        "not_authorized",
        "privacy_denied",
        "permission_denied",
        "user_lock_required",
        "safety_denied",
        "confirmation_required",
        "blocked",
        "executor_busy",
        "cursor_changed",
        "driver_preflight",
        "stale_frame",
        "fresh_frame_required",
        "repeat_action_or_frame",
        "repeat_action",
        "context_changed",
        "missing_window",
        "outside_region",
        "window_changed",
        "interrupted",
        "cancelled",
        "unknown_error",
    }
)


def _sum_usage(
    state: TaskState, attempts: tuple[TokenUsage | None, ...]
) -> TokenUsage | None:
    """Keep each subtotal unknown if any contributing dispatch lacks that field."""
    if not attempts:
        return state.usage
    receipts = ([state.usage] if state.api_calls else []) + list(attempts)
    validated = [
        TokenUsage.model_validate(item.model_dump(warnings=False)) if item else None
        for item in receipts
    ]
    totals: dict[str, int | None] = {}
    for field in TokenUsage.model_fields:
        total = 0
        for receipt in validated:
            value = getattr(receipt, field) if receipt else None
            if value is None:
                totals[field] = None
                break
            total += value
        else:
            totals[field] = total
    if all(value is None for value in totals.values()):
        return None
    return TokenUsage.model_validate(totals)


def _check_step(state: TaskState, step: StepRecord, status: str) -> None:
    request = step.action.root
    after = step.feedback.after_frame_id if step.feedback else None
    for previous in state.action_history:
        # Check before eviction, including the oldest retained record.
        if previous.action.root.action_id == request.action_id:
            raise ValueError("duplicate action")
        if previous.action.root.frame_id == request.frame_id:
            raise ValueError("reused source frame")
        old_after = previous.feedback.after_frame_id if previous.feedback else None
        if after is not None and after in {previous.action.root.frame_id, old_after}:
            raise ValueError("reused verification frame")

    if step.result and step.result.status == "DRY_RUN":
        if status not in {"PAUSED", "FAILED", "CANCELLED"} or after is not None:
            raise ValueError("dry runs must stop without a follow-up frame")
    if status in {"FAILED", "CANCELLED"}:
        return
    if request.action == "ask_user" and status != "WAITING_FOR_USER":
        raise ValueError("ask_user must wait for user input")
    if step.result and step.result.status == "UNCERTAIN":
        if status not in {"PAUSED", "WAITING_FOR_USER"}:
            raise ValueError("uncertain delivery requires intervention")


def advance(
    state: TaskState,
    *,
    status: str,
    step: StepRecord | None = None,
    attempts: tuple[TokenUsage | None, ...] = (),
    error: str | None = None,
) -> TaskState:
    """Return a new validated snapshot or raise ValueError for an invalid event.

    Only RUNNING may issue a step or send requests. Pass one logical request's
    dispatch delta, including retries, exactly once. Never append the final
    ModelResponse.usage again. A missing receipt is one None entry.
    """
    # Validating an existing frozen instance alone can trust unchecked copies.
    data = state.model_dump(warnings=False)
    state = TaskState.model_validate(data)
    if status not in _TRANSITIONS.get(state.status, set()):
        raise ValueError("illegal task transition")
    if status == "SUCCESS" and step is None:
        raise ValueError("success requires new task evidence in this transition")
    if not isinstance(attempts, tuple) or any(
        item is not None and not isinstance(item, TokenUsage) for item in attempts
    ):
        raise ValueError("invalid dispatch delta")
    issuing = step is not None or bool(attempts)
    if issuing and state.status != "RUNNING":
        raise ValueError("task is not running")
    # A terminal report can still settle already dispatched requests. The
    # caller must enforce the limit before observation or dispatch.
    if state.current_step >= state.max_steps and (
        step is not None or status == "RUNNING"
    ):
        raise ValueError("step limit reached")

    history = state.action_history
    if history and history[-1].result and history[-1].result.status == "UNCERTAIN":
        if issuing or status in {"RUNNING", "SUCCESS"}:
            raise ValueError("cannot replay an uncertain result")

    retries = max(0, len(attempts) - 1)
    if step is not None:
        step = StepRecord.model_validate(step.model_dump(warnings=False))
        _check_step(state, step, status)
        # A gateway retry may already be included in the step's retry count.
        retries = max(retries, step.retry_count)
        if step.retry_count != retries:
            step = StepRecord.model_validate(
                step.model_dump() | {"retry_count": retries}
            )
        history = (*history, step)
        if step.result and step.result.error and error is None:
            error = step.result.error
    if status == "FAILED" and error is None:
        error = "unknown_error"
    errors = state.errors
    if error is not None:
        errors += (error if error in ERROR_CODES else "unknown_error",)

    # v1 recursively checks action/result/feedback links, independent after
    # frames and, for SUCCESS, the last step's task-level PASS.
    data.update(
        status=status,
        current_step=state.current_step + int(step is not None),
        action_history=tuple(item.model_dump() for item in history[-HISTORY_WINDOW:]),
        retry_count=state.retry_count + retries,
        api_calls=state.api_calls + len(attempts),
        usage=_sum_usage(state, attempts),
        errors=errors,
    )
    return TaskState.model_validate(data)
