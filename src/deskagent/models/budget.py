"""Count replay attempts and reserve their worst-case cost in millionths of a fen."""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import count
from threading import Lock

from deskagent.schemas.task import TokenUsage


@dataclass(frozen=True)
class Attempt:
    """One dispatch, with only local identifiers and numeric or classified data."""

    request_id: str
    error: str | None = "pending"
    latency_ms: float | None = None
    usage: TokenUsage | None = None
    response_issue: str | None = None
    reported_total_tokens: int | None = None


class RequestBudget:
    """Share a finite replay allowance across gateway calls.

    Input includes the image and assumes no cache discount. Output includes
    reasoning. Reservations hold capacity until the final dispatch check.
    Once dispatched, even an attempt with an unknown outcome stays charged.
    """

    def __init__(
        self,
        *,
        max_attempts: int,
        limit_fen: int,
        input_token_bound: int,
        output_token_bound: int,
        input_fen_per_million: int,
        output_fen_per_million: int,
    ) -> None:
        for value in (max_attempts, limit_fen):
            if type(value) is not int or value < 0:
                raise ValueError("expected a nonnegative integer limit")
        for value in (
            input_token_bound,
            output_token_bound,
            input_fen_per_million,
            output_fen_per_million,
        ):
            if type(value) is not int or value <= 0:
                raise ValueError("expected a positive integer bound or rate")
        self._cost_microfen = (
            input_token_bound * input_fen_per_million
            + output_token_bound * output_fen_per_million
        )
        self._capacity = min(max_attempts, limit_fen * 1_000_000 // self._cost_microfen)
        self._input_bound = input_token_bound
        self._output_bound = output_token_bound
        self._tickets = count()
        self._pending: dict[int, str] = {}
        self._history: list[Attempt] = []
        self._lock = Lock()

    @property
    def history(self) -> tuple[Attempt, ...]:
        """Return dispatched attempts in order, including those awaiting replies."""
        with self._lock:
            return tuple(self._history)

    @property
    def attempts(self) -> int:
        """Count dispatched calls, including timeouts and retries."""
        with self._lock:
            return len(self._history)

    @property
    def reserved_microfen(self) -> int:
        """Include both temporary holds and non-refundable dispatches."""
        with self._lock:
            return (len(self._history) + len(self._pending)) * self._cost_microfen

    def reserve(self, request_id: str) -> int | None:
        """Hold one slot until begin() consumes the unique ticket."""
        with self._lock:
            if len(self._history) + len(self._pending) >= self._capacity:
                return None
            ticket = next(self._tickets)
            self._pending[ticket] = request_id
            return ticket

    def begin(self, ticket: int, *, authorize: Callable[[], bool]) -> int | str:
        """Consume a hold at dispatch, returning an index or a safe denial code.

        Never run the host's probe under the ledger lock. A result obtained
        before blocking on another writer must not authorize a later send.
        """
        while True:
            if authorize() is not True:
                with self._lock:
                    del self._pending[ticket]
                return "not_authorized"
            if self._lock.acquire(blocking=False):
                break
            # Wait for the competing update, then probe outside the lock again.
            with self._lock:
                if self._capacity == 0:
                    del self._pending[ticket]
                    return "budget_exhausted"
        try:
            request_id = self._pending.pop(ticket)
            # Another response may have invalidated the bounds during preparation.
            if self._capacity == 0:
                return "budget_exhausted"
            index = len(self._history)
            self._history.append(Attempt(request_id))
            return index
        finally:
            self._lock.release()

    def check_usage(self, usage: TokenUsage, total_tokens: int | None) -> bool:
        """Stop further reservations if a receipt disproves the assumed bounds."""
        # With one subtotal missing, the other still narrows the possible total.
        inputs = usage.input_tokens
        outputs = usage.output_tokens
        max_total = (self._input_bound if inputs is None else inputs) + (
            self._output_bound if outputs is None else outputs
        )
        for observed, bound in (
            (inputs, self._input_bound),
            (usage.cached_tokens, self._input_bound),
            (outputs, self._output_bound),
            (usage.reasoning_tokens, self._output_bound),
            (total_tokens, max_total),
        ):
            if observed is not None and observed > bound:
                with self._lock:
                    self._capacity = 0
                return False
        return True

    def record(
        self,
        index: int,
        *,
        error: str | None,
        latency_ms: float,
        usage: TokenUsage | None,
        response_issue: str | None = None,
        reported_total_tokens: int | None = None,
    ) -> None:
        """Attach a sanitized outcome without releasing the reservation."""
        with self._lock:
            entry = self._history[index]
            self._history[index] = Attempt(
                request_id=entry.request_id,
                error=error,
                latency_ms=latency_ms,
                usage=usage,
                response_issue=response_issue,
                reported_total_tokens=reported_total_tokens,
            )
