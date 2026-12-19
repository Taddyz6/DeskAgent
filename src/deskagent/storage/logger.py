"""Per-run JSON lines with opaque references and an explicit field allowlist."""

import json
import logging
from datetime import UTC, datetime
from hashlib import blake2s
from math import isfinite
from secrets import token_bytes
from typing import TextIO

from deskagent.schemas import TaskState
from deskagent.schemas.task import StepRecord


class LogWriteError(RuntimeError):
    """A run event could not be delivered to its configured sink."""


class RunLog:
    """Record ordered on_state notifications, once per step or status update.

    The host supplies trusted error categories. Unrecognized strings never
    reach the sink. A new instance starts a new task and reference namespace.
    """

    def __init__(
        self,
        *,
        error_codes: frozenset[str],
        stream: TextIO | None = None,
        replay: bool = False,
        live_api: bool = False,
    ) -> None:
        self._key = token_bytes(16)
        self._stream = stream
        self._error_codes = error_codes
        self.replay = replay
        self.live_api = live_api
        self._steps = 0
        self._errors = 0
        self.previews = 0
        self.executions = 0
        self.replayed = 0
        self.inputs = 0
        self.uncertain = 0

    def _ref(self, identifier: str) -> str:
        return blake2s(identifier.encode(), key=self._key, digest_size=12).hexdigest()

    def _step_fields(self, step: StepRecord) -> dict[str, object]:
        request = step.action.root
        result = step.result
        feedback = step.feedback
        if result:
            if result.status == "DRY_RUN":
                self.previews += 1
            elif result.status == "UNCERTAIN":
                self.uncertain += 1
            elif result.status == "EXECUTED":
                if self.replay:
                    self.replayed += 1
                else:
                    self.executions += 1
                    if request.action != "wait":
                        self.inputs += 1
        return {
            "action_id": self._ref(request.action_id),
            "frame_id": self._ref(request.frame_id),
            "action": request.action,
            "execution": result.status if result else None,
            "execute_ms": result.execute_ms if result else None,
            "feedback": feedback.verdict if feedback else None,
            "scope": feedback.scope if feedback else None,
            "after_frame_id": (
                self._ref(feedback.after_frame_id)
                if feedback and feedback.after_frame_id
                else None
            ),
            "verify_ms": feedback.verify_ms if feedback else None,
            "step_ms": step.elapsed_ms,
            "step_retries": step.retry_count,
        }

    def record(self, state: TaskState, *, elapsed_ms: float) -> dict[str, object]:
        """Emit one event to the injected stream or the module's INFO logger."""
        if (
            type(elapsed_ms) not in (int, float)
            or not isfinite(elapsed_ms)
            or elapsed_ms < 0
        ):
            raise ValueError("invalid elapsed time")
        state = TaskState.model_validate(state.model_dump(warnings=False))
        fields: dict[str, object] = {}
        error = None
        if state.current_step != self._steps:
            if state.current_step != self._steps + 1 or not state.action_history:
                raise ValueError("missing step notification")
            step = state.action_history[-1]
            fields = self._step_fields(step)
            if step.result:
                error = step.result.error
        if len(state.errors) > self._errors:
            error = state.errors[-1]
        if error is not None and error not in self._error_codes:
            error = "unknown_error"
        usage = state.usage
        fields.update(
            timestamp=datetime.now(UTC).isoformat(),
            task_id=self._ref(state.task_id),
            step_id=state.current_step,
            status=state.status,
            elapsed_ms=elapsed_ms,
            retry_count=state.retry_count,
            error=error,
            api_calls=state.api_calls if self.live_api else 0,
            simulated_api_calls=0 if self.live_api else state.api_calls,
            input_tokens=usage.input_tokens if usage else None,
            output_tokens=usage.output_tokens if usage else None,
            cached_tokens=usage.cached_tokens if usage else None,
            reasoning_tokens=usage.reasoning_tokens if usage else None,
            live_api=self.live_api,
            replay=self.replay,
            previews=self.previews,
            replayed=self.replayed,
            executions=self.executions,
            inputs=self.inputs,
            uncertain=self.uncertain,
        )
        self._steps = state.current_step
        self._errors = len(state.errors)
        line = json.dumps(fields, allow_nan=False)
        try:
            if self._stream is None:
                logging.getLogger(__name__).info("%s", line)
            else:
                self._stream.write(line + "\n")
        except Exception as exc:
            # An injected sink can fail with arbitrary private details.
            raise LogWriteError("run log unavailable") from exc
        return fields
