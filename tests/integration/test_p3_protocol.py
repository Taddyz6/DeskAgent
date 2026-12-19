"""Exercise the V1 parser through a local Chat transport and approved PNG."""

from base64 import b64encode
from hashlib import sha256
from io import BytesIO
from typing import Any

import pytest
from PIL import Image

from deskagent.models.base import UploadGrant
from deskagent.models.budget import RequestBudget
from deskagent.models.doubao import DoubaoGUIModel
from deskagent.models.v1_protocol import V1Protocol
from deskagent.schemas import Observation
from deskagent.schemas.action import FinishAction
from deskagent.schemas.observation import LogicalBounds
from deskagent.schemas.task import TaskState


MODEL = "doubao-seed-2-1-lite-260915"
FRAME = Observation(
    frame_id="f",
    image_ref="image",
    display_id="fake",
    pixel_width=64,
    pixel_height=64,
    logical_width=64,
    logical_height=64,
    origin_x=0,
    origin_y=0,
    captured_at=1,
    capture_ms=1,
)
DRAFT = TaskState(
    task_id="T04",
    instruction="Type the draft only: Meet at 09:30",
    success_condition="private-goal",
)
TYPE = (
    '<seed:tool_call><function name="type">'
    '<parameter name="content" string="true">Meet at 09:30</parameter>'
    "</function></seed:tool_call>"
)


def _gateway(task: TaskState, protocol: V1Protocol, reply: str, *, revoke=False):
    stream = BytesIO()
    Image.new("RGB", (64, 64), "blue").save(stream, format="PNG")
    png = stream.getvalue()
    approved = UploadGrant(
        observation=FRAME,
        region=LogicalBounds(x=0, y=0, width=64, height=64),
        instruction=task.instruction,
        png_sha256=sha256(png).hexdigest(),
        redacted=True,
    )
    calls = []

    def chat(route: str, body: dict[str, Any], *, timeout_s: float) -> object:
        assert route == "/api/v3/chat/completions"
        assert body == {
            "model": MODEL,
            "stream": False,
            "messages": [
                {"role": "system", "content": protocol.system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": task.instruction},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64,"
                                + b64encode(png).decode(),
                                "detail": "high",
                            },
                        },
                    ],
                },
            ],
        }
        calls.append(route)
        return {
            "model": MODEL,
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": reply},
                }
            ],
        }

    return DoubaoGUIModel(
        model_id=MODEL,
        enabled=True,
        parse_action=protocol,
        system_prompt=protocol.system_prompt,
        transport=chat,
        current_grant=lambda: None if calls and revoke else approved,
        resolve_image={"image": png}.__getitem__,
        budget=RequestBudget(
            max_attempts=1,
            limit_fen=1,
            input_token_bound=4096,
            output_token_bound=512,
            input_fen_per_million=1,
            output_fen_per_million=1,
        ),
    ), calls


def test_approved_task_uses_only_authorized_text_and_frame():
    model, calls = _gateway(DRAFT, V1Protocol(allowed_text="Meet at 09:30"), TYPE)
    other = DRAFT.model_copy(update={"instruction": "send the draft"})
    for task, frame in [
        (other, FRAME),
        (DRAFT, FRAME.model_copy(update={"frame_id": "stale"})),
    ]:
        denied = model.predict_action(task, frame)
        assert denied.action is None and denied.error in {
            "privacy_denied",
            "stale_frame",
        }
    assert not calls and not model.budget.history
    result = model.predict_action(DRAFT, FRAME)
    assert len(calls) == 1
    assert result.action is not None
    candidate = result.action.root
    assert result.task_id == DRAFT.task_id
    assert (candidate.action, candidate.frame_id) == ("type", FRAME.frame_id)
    assert candidate.target == DRAFT.instruction
    assert candidate.expected_effect == DRAFT.success_condition
    assert model.predict_action(DRAFT, FRAME).error == "budget_exhausted"
    assert len(calls) == 1


def test_finish_only_proposes_the_unmodified_answer():
    task = TaskState(
        task_id="T03",
        instruction="Read the displayed file",
        success_condition="exact",
    )
    answer = "山水\nDesk 007"
    model, _ = _gateway(task, V1Protocol(allow_answer=True), answer)
    response = model.predict_action(task, FRAME)
    assert response.action is not None
    assert isinstance(response.action.root, FinishAction)
    assert response.action.root.parameters.result == answer
    assert task.status == "PENDING" and not task.action_history


@pytest.mark.parametrize("revoked", [False, True])
def test_invalid_or_revoked_reply_never_exposes_body(revoked):
    model, calls = _gateway(
        DRAFT,
        V1Protocol(allowed_text="Meet at 09:30"),
        TYPE if revoked else TYPE + "private-reply",
        revoke=revoked,
    )
    response = model.predict_action(DRAFT, FRAME)
    assert len(calls) == model.budget.attempts == 1
    assert response.action is None
    assert response.error == ("not_authorized" if revoked else "invalid_action")
    evidence = response.model_dump_json() + repr(model.budget.history)
    assert "private" not in evidence and "Meet" not in evidence
