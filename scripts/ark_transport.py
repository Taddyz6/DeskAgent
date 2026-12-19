"""Direct, non-streaming HTTPS for one approved Ark request at a time."""

import http.client
import json
import signal
import ssl
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NoReturn

from deskagent.models.base import Completion
from deskagent.models.doubao import _content, _usage
from deskagent.schemas.task import TokenUsage

if TYPE_CHECKING:
    import ark_guard
    import ark_inputs
else:
    from scripts import ark_guard, ark_inputs

ROUTE = "/api/v3/chat/completions"
TIMEOUT_S = 30.0
_MAX_BYTES = 64 * 1024


def _timeout(*_: object) -> NoReturn:
    raise TimeoutError


@contextmanager
def _deadline(seconds: float) -> Iterator[None]:
    """Bound DNS, TLS and slow reads together on the macOS CLI main thread."""
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise ValueError("timer unavailable")
    previous = signal.signal(signal.SIGALRM, _timeout)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate field")
    return fields


def _invalid_number(value: str) -> NoReturn:
    raise ValueError("invalid number")


@dataclass(repr=False)
class Attempt:
    """Single-use GUI transport with a sanitized accounting record for any outcome."""

    batch: ark_guard.Batch
    index: int
    enabled: bool
    sent: bool = False
    model_verified: bool = False
    issue: str | None = None
    http_status: int | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)

    def __call__(
        self, route: str, body: dict[str, Any], *, timeout_s: float
    ) -> dict[str, Any]:
        """Freeze actual bytes before reserving. Never follow a redirect or retry."""
        self.issue = "invalid_request"
        if (
            self.enabled is not True
            or self.sent
            or route != ROUTE
            or timeout_s != TIMEOUT_S
        ):
            raise ValueError
        wire = ark_inputs.encode_request(self.index, body)
        # Do not opt in to SSLKEYLOGFILE or an environment HTTP proxy.
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.load_default_certs()
        self.issue = "not_authorized"
        key = self.batch.reserve(self.index)
        self.issue = "transport_error"
        try:
            with (
                _deadline(timeout_s),
                closing(
                    http.client.HTTPSConnection(
                        "ark.cn-beijing.volces.com", timeout=timeout_s, context=context
                    )
                ) as connection,
            ):
                connection.set_debuglevel(0)
                connection.connect()
                headers = {
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                }
                # A handshake can outlive the grant. Do not send even the key
                # if authorization has disappeared while connecting.
                if not self.batch.authorized():
                    self.issue = "not_authorized"
                    raise ValueError
                self.sent = True
                connection.request("POST", ROUTE, body=wire, headers=headers)
                response = connection.getresponse()
                if type(response.status) is int and 100 <= response.status <= 599:
                    self.http_status = response.status
                if self.http_status != 200:
                    self.issue = "http_error"
                    raise ValueError
                self.issue = "invalid_response"
                length = response.getheader("Content-Length")
                data = response.read(_MAX_BYTES + 1)
                if len(data) > _MAX_BYTES or (
                    length is not None and length != str(len(data))
                ):
                    raise ValueError
        except TimeoutError:
            self.issue = "timeout"
            raise
        except (OSError, http.client.HTTPException) as exc:
            self.issue = "transport_error"
            raise OSError("request failed") from exc
        return self._validate(data)

    def _validate(self, data: bytes) -> dict[str, Any]:
        reply = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_unique,
            parse_constant=_invalid_number,
        )
        if not isinstance(reply, dict):
            raise ValueError
        self.model_verified = reply.get("model") == ark_inputs.MODEL
        self.issue = "invalid_usage"
        counts, total = _usage(reply.get("usage"))
        Completion(None, counts, total)  # Check cached/reasoning subtotals too.
        if counts is None or any(
            n is not None and n > 2**63 - 1 for n in counts.model_dump().values()
        ):
            raise ValueError
        self.usage = counts
        if not counts.input_tokens or not counts.output_tokens or total is None:
            raise ValueError
        if (
            counts.input_tokens > ark_guard.INPUT_BOUND
            or counts.output_tokens > ark_inputs.OUTPUT_BOUND
        ):
            self.issue = "usage_exceeded"
            raise ValueError
        if not self.model_verified:
            self.issue = "model_mismatch"
            raise ValueError
        self.issue = "invalid_response"
        if reply.get("error") is not None or not _content(reply):
            raise ValueError
        choice = reply["choices"][0]
        if (
            type(choice.get("index")) is not int
            or choice["index"] != 0
            or "delta" in choice
        ):
            raise ValueError
        if not self.batch.authorized():
            self.issue = "not_authorized"
            raise ValueError
        self.issue = None
        return reply

    def receipt(self, status: str, latency_ms: int) -> dict[str, Any]:
        """Never include provider strings or infer charges from a mismatched model."""
        estimate = None
        inputs, outputs = self.usage.input_tokens, self.usage.output_tokens
        if self.model_verified and self.issue != "invalid_usage" and inputs and outputs:
            cached = self.usage.cached_tokens or 0
            estimate = (
                (inputs - cached) * ark_guard.INPUT_RATE
                + cached * ark_guard.CACHED_RATE
                + outputs * ark_guard.OUTPUT_RATE
            )
        return {
            "index": self.index,
            "sent": self.sent,
            "status": status,
            "model_verified": self.model_verified,
            "latency_ms": latency_ms,
            "http_status": self.http_status,
            "input_tokens": inputs,
            "output_tokens": outputs,
            "cached_tokens": self.usage.cached_tokens,
            "reasoning_tokens": self.usage.reasoning_tokens,
            "estimated_microfen": estimate,
        }
