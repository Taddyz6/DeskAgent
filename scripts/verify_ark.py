"""Preflight a frozen synthetic batch. Only Master may opt in with --live."""

import json
import sys
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

if __package__ in (None, ""):
    # Direct script execution puts only scripts/ on the module search path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deskagent.models.base import UploadGrant
from deskagent.models.budget import RequestBudget
from deskagent.models.doubao import DoubaoGUIModel
from deskagent.models.parser import parse_action
from deskagent.perception.coordinates import FrameCoordinates
from deskagent.schemas import TaskState
from deskagent.schemas.action import ClickAction, Point
from deskagent.schemas.observation import LogicalBounds
from experiments.grounding.baseline import metric

if TYPE_CHECKING:
    import ark_guard
    import ark_inputs
    import ark_transport
    import test_api
else:
    from scripts import ark_guard, ark_inputs, ark_transport, test_api

_CONTROLS = len(test_api.CASES)
_DEV_SIZE = ark_inputs.BATCH_SIZE - _CONTROLS


def _click(
    attempt: ark_transport.Attempt, case: ark_inputs.Case, budget: RequestBudget
) -> str:
    frame, png = case.observation, case.png
    if frame is None or png is None:
        return "invalid_request"
    grant = UploadGrant(
        observation=frame,
        region=LogicalBounds(
            x=frame.origin_x,
            y=frame.origin_y,
            width=frame.logical_width,
            height=frame.logical_height,
        ),
        png_sha256=sha256(png).hexdigest(),
        instruction=case.instruction,
        redacted=True,
    )
    model = DoubaoGUIModel(
        model_id=ark_inputs.MODEL,
        enabled=attempt.enabled,
        current_grant=lambda: grant if attempt.batch.authorized() else None,
        resolve_image={frame.image_ref: png}.__getitem__,
        budget=budget,
        parse_action=parse_action,
        transport=attempt,
        system_prompt=test_api.CLICK_PROMPT,
        max_retries=0,
        timeout_s=ark_transport.TIMEOUT_S,
    )
    task = TaskState(
        task_id=case.name,
        instruction=case.instruction,
        success_condition="One native click on the indicated target",
    )
    result = model.predict_action(task, frame)
    if result.action is None:
        return attempt.issue or result.error or "invalid_action"
    click = result.action.root
    if (
        not isinstance(click, ClickAction)
        or not isinstance(click.parameters, Point)
        or click.coordinate_space != "model_pixels"
    ):
        return "invalid_action"
    raw = FrameCoordinates(frame).convert(
        click.parameters, "model_pixels", "screenshot_pixels", current=frame
    )
    if case.sample is None:
        return "ok" if 24 <= raw.x < 40 and 24 <= raw.y < 40 else "control_failed"
    prediction = metric.Prediction(
        sample_id=case.name,
        frame_id=frame.frame_id,
        coordinate_space="screenshot_pixels",
        point=raw,
    )
    # Use the scorer on the pinned in-memory sample, never reopen a changed manifest.
    return metric._classify(case.sample, prediction)


def _step(
    attempt: ark_transport.Attempt, case: ark_inputs.Case, budget: RequestBudget
) -> str:
    if attempt.index >= 2:
        return _click(attempt, case, budget)
    reply = attempt(ark_transport.ROUTE, case.body(), timeout_s=ark_transport.TIMEOUT_S)
    answer = reply["choices"][0]["message"]["content"].strip()
    return "ok" if answer == ("OK", "BLUE")[attempt.index] else "control_failed"


def _run(
    plan: tuple[ark_inputs.Case, ...], live: bool, rows: list[dict[str, Any]]
) -> str:
    if live is not True:
        return "offline"
    # The gateway needs a finite capacity. Provide exactly the planned clicks,
    # rounding the full undiscounted estimate up to whole fen.
    clicks = len(plan) - 2
    budget = RequestBudget(
        max_attempts=clicks,
        limit_fen=(clicks * ark_guard.COST_MICROFEN + 999999) // 1000000,
        input_token_bound=ark_guard.INPUT_BOUND,
        output_token_bound=ark_inputs.OUTPUT_BOUND,
        input_fen_per_million=ark_guard.INPUT_RATE,
        output_fen_per_million=ark_guard.OUTPUT_RATE,
    )
    with ark_guard.open_batch() as batch:
        for index, case in enumerate(plan):
            attempt = ark_transport.Attempt(batch, index, live)
            start = perf_counter()
            try:
                status = _step(attempt, case, budget)
            except KeyboardInterrupt:
                status = "interrupted"
            except Exception:
                # Final privacy boundary for transport, file and parser exceptions.
                status = attempt.issue or "verification_failed"
            if batch.reserved_count > index:
                receipt = attempt.receipt(
                    status, round((perf_counter() - start) * 1000)
                )
                rows.append(receipt)
                try:
                    batch.record(receipt)
                except (ValueError, OSError):
                    return "record_failed"
            if status not in ark_guard.SUCCESS:
                return status
    return "complete"


def _report(status: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    dev = [row["status"] for row in rows[_CONTROLS:] if row["sent"]]
    hits, misses = dev.count("hit"), dev.count("miss")
    sent = [row for row in rows if row["sent"]]
    unknown_cost = sum(row["estimated_microfen"] is None for row in sent)
    known = sum(row["estimated_microfen"] or 0 for row in sent)
    return {
        "status": status,
        "model": ark_inputs.MODEL,
        "planned": ark_inputs.BATCH_SIZE,
        "sent": len(sent),
        "reserved_microfen": len(rows) * ark_guard.COST_MICROFEN,
        "known_estimated_microfen": known,
        "estimated_microfen": None if unknown_cost else known,
        "unknown_cost": unknown_cost,
        "unknown_usage": sum(
            row["input_tokens"] is None or row["output_tokens"] is None for row in sent
        ),
        "dev": {
            "hits": hits,
            "total": _DEV_SIZE,
            "misses": misses,
            "failed": len(dev) - hits - misses,
            "unrun": _DEV_SIZE - len(dev),
        },
        "receipts": rows,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Only a standalone --live opens a batch. Never echo unknown arguments."""
    args = list(sys.argv[1:] if argv is None else argv)
    live = args == ["--live"]
    rows: list[dict[str, Any]] = []
    status = "invalid_arguments"
    if live or not args:
        try:
            plan = ark_inputs.cases()
        except (Exception, KeyboardInterrupt):
            status = "invalid_plan"
        else:
            try:
                status = _run(plan, live, rows)
            except (Exception, KeyboardInterrupt):
                status = "batch_unavailable"
    print(json.dumps(_report(status, rows), sort_keys=True))
    return 0 if status in ("offline", "complete") else 1


if __name__ == "__main__":
    raise SystemExit(main())
