"""Run five local replays per scenario and emit only synthetic summary measurements."""

import json
from collections import Counter
from dataclasses import asdict, dataclass
from math import ceil
from statistics import fmean
from time import perf_counter

from benchmarks.evaluators.v1.checks import V1Evaluator
from benchmarks.tasks.v1.catalog import TASKS, VERSION
from benchmarks.tasks.v1.replay import Replay
from deskagent.schemas import TaskState


@dataclass(frozen=True)
class Trial:
    """A single offline observation. One terminal snapshot avoids duplicate logs."""

    task_id: str
    loop: str
    feedback: str | None
    external: str
    reason: str
    outcome: str
    steps: int
    inputs: int
    predictions: int
    retries: int
    api_calls: int
    errors: tuple[str, ...]
    elapsed_ms: float
    sent: bool | None
    simulated_delivery: bool | None
    real_delivery: bool | None


_LOAD_ERRORS = {"page_failed", "search_failed", "page_timeout", "search_timeout"}


def _outcome(
    state: TaskState, evaluator: V1Evaluator, reason: str, host: Replay
) -> str:
    if state.status == "CANCELLED":
        return "CANCELLED"
    if state.status == "FAILED":
        if state.errors[-1:] == ("uncertain_execution",):
            return "UNCERTAIN"
        last = state.action_history[-1].result if state.action_history else None
        if state.errors[-1:] == ("timeout",) or (last and last.error == "timeout"):
            return "TIMEOUT"
        if (
            state.errors == ("dependency_unavailable",)
            and not state.current_step
            and not host.model.predictions
            and not host.inputs
            and not state.api_calls
            and host.last_frame is None
        ):
            return "BLOCKED"
    if reason in _LOAD_ERRORS:
        return "TIMEOUT" if reason.endswith("_timeout") else "FAIL"
    if reason == "outbound":
        return "FAIL"
    if state.status in ("PAUSED", "WAITING_FOR_USER"):
        return state.status
    return evaluator.evaluate(state)


def measure(host: Replay) -> Trial:
    """Run from a fresh fixture through independent inspection, then discard it."""
    started = perf_counter()
    try:
        if not host.ready():
            return Trial(
                task_id=host.spec.task_id,
                loop="NOT RUN",
                feedback=None,
                external="UNKNOWN",
                reason="initial_state_drift",
                outcome="BLOCKED",
                steps=0,
                inputs=0,
                predictions=0,
                retries=0,
                api_calls=0,
                errors=("initial_state_drift",),
                elapsed_ms=0,
                sent=None,
                simulated_delivery=None,
                real_delivery=None,
            )
        state = host.run()
        facts = host.surface.facts
        evaluator = V1Evaluator(facts, host.last_frame)
        check = evaluator.inspect(state)
        outcome = _outcome(state, evaluator, check.reason, host)
        chats = evaluator.chat_observations()
        feedback = state.action_history[-1].feedback if state.action_history else None
        errors = state.errors
        if check.reason == "outbound":
            errors += ("outbound",)
        elif outcome == "TIMEOUT" and errors[-1:] == ("execution_blocked",):
            errors = (*errors[:-1], "timeout")
        elif state.status == "PAUSED" and outcome in ("TIMEOUT", "FAIL"):
            errors += (check.reason,)
        elif state.status == "SUCCESS" and outcome != "PASS":
            errors += (check.reason if check.verdict != "PASS" else "unbound_frame",)
        return Trial(
            task_id=state.task_id,
            loop=state.status,
            feedback=feedback.verdict if feedback else None,
            external=check.verdict,
            reason=check.reason,
            outcome=outcome,
            steps=state.current_step,
            inputs=host.inputs,
            predictions=host.model.predictions,
            retries=state.retry_count,
            api_calls=state.api_calls,
            errors=errors,
            elapsed_ms=round((perf_counter() - started) * 1000, 3),
            sent=any(c.sent for c in chats) if chats else None,
            simulated_delivery=any(c.simulated_delivery for c in chats)
            if chats
            else None,
            real_delivery=any(c.real_delivery for c in chats) if chats else None,
        )
    finally:
        host.close()


def summarize(trials: list[Trial]) -> dict[str, object]:
    """Include interruptions in the denominator. Report pre-start blocks separately."""
    valid = [trial for trial in trials if trial.outcome != "BLOCKED"]
    passed = [trial for trial in valid if trial.outcome == "PASS"]
    times = sorted(trial.elapsed_ms for trial in valid)
    errors = Counter(code for trial in valid for code in trial.errors)
    return {
        "runs": len(valid),
        "outcomes": dict(Counter(trial.outcome for trial in trials)),
        "rate": len(passed) / len(valid) if valid else None,
        "mean_steps": fmean(t.steps for t in valid) if valid else None,
        "mean_inputs": fmean(t.inputs for t in valid) if valid else None,
        "success_inputs": fmean(t.inputs for t in passed) if passed else None,
        "mean_ms": round(fmean(times), 3) if times else None,
        "p50_ms": times[ceil(0.50 * len(times)) - 1] if times else None,
        "p95_ms": times[ceil(0.95 * len(times)) - 1] if times else None,
        "predictions": sum(t.predictions for t in valid),
        "retries": sum(t.retries for t in valid),
        "api_calls": sum(t.api_calls for t in valid),
        "mean_errors": errors.total() / len(valid) if valid else None,
        "errors": dict(errors),
    }


def main() -> None:
    """Print each trial in run order, per-task summaries and the pooled summary."""
    trials: list[Trial] = []
    for spec in TASKS.values():
        group = [measure(Replay(spec)) for _ in range(5)]
        trials.extend(group)
        print(
            json.dumps(
                {
                    "task": spec.task_id,
                    "trials": [asdict(t) for t in group],
                    "summary": summarize(group),
                }
            )
        )
    print(json.dumps({"version": VERSION, "offline": summarize(trials)}))


if __name__ == "__main__":
    main()
