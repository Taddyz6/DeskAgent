"""Synthetic provider bodies for the restricted V1 Chat protocol."""

from typing import Any

import pytest

from deskagent.models.parser import parse_action
from deskagent.models.v1_protocol import V1Protocol
from deskagent.schemas import Observation
from deskagent.schemas.action import FinishAction, HotkeyAction, TypeAction


def _block(name: str, key: str, value: str) -> str:
    return (
        f'<seed:tool_call>\n<function name="{name}">'
        f'<parameter name="{key}" string="true">{value}</parameter>'
        "</function>\n</seed:tool_call>"
    )


CLICK = _block("click", "point", "<point>125 750</point>")
DRAFT = _block("type", "content", "Meet at 09:30")
ENTER = _block("hotkey", "key", "enter")
FRAME = Observation(
    frame_id="frame-1",
    image_ref="opaque",
    display_id="fixture",
    pixel_width=64,
    pixel_height=64,
    logical_width=32,
    logical_height=32,
    origin_x=0,
    origin_y=0,
    captured_at=1,
    capture_ms=2,
)


def _parse(
    protocol: V1Protocol,
    body: str,
    *,
    observation: Observation = FRAME,
    action_id: str = "a",
):
    return protocol(
        body,
        observation=observation,
        action_id=action_id,
        target="visible field",
        expected_effect="ready",
    ).root


def test_click_is_identical_to_p2_and_binds_local_context():
    expected = parse_action(
        CLICK,
        observation=FRAME,
        action_id="a",
        target="visible field",
        expected_effect="ready",
    )
    assert _parse(V1Protocol(), CLICK) == expected.root
    assert _parse(V1Protocol(allow_answer=True), CLICK) == expected.root


def test_literal_type_preserves_spaces_and_never_grants_enter():
    value = '  a "b" : /  '
    protocol = V1Protocol(allowed_text=value)
    request = _parse(protocol, _block("type", "content", value))
    assert isinstance(request, TypeAction)
    assert request.parameters.text == value
    assert (request.action_id, request.frame_id) == ("a", "frame-1")
    assert (request.target, request.expected_effect) == ("visible field", "ready")
    assert value not in repr(protocol) and value not in protocol.system_prompt
    assert 'name="type"' in protocol.system_prompt
    assert 'name="hotkey"' not in protocol.system_prompt
    with pytest.raises(ValueError):
        _parse(protocol, ENTER)


def test_enter_is_separate_and_opt_in():
    protocol = V1Protocol(allow_enter=True)
    request = _parse(protocol, " \n" + ENTER + "\t")
    assert isinstance(request, HotkeyAction)
    assert request.parameters.keys == ("enter",)
    assert 'name="hotkey"' in protocol.system_prompt
    assert 'name="type"' not in protocol.system_prompt
    with pytest.raises(ValueError):
        _parse(protocol, DRAFT)


@pytest.mark.parametrize("body", [DRAFT, ENTER, "success", "山水\nDesk 007"])
def test_defaults_are_click_only(body):
    with pytest.raises(ValueError):
        _parse(V1Protocol(), body)


@pytest.mark.parametrize(
    "value",
    [
        "",
        "a\n",
        "a\r",
        "a\t",
        "a\x00",
        "a\x7f",
        "山",
        "a\\n",
        "a\\r",
        "a&#10;",
        "<tag>",
        "x" * 4097,
        True,
        12,
    ],
)
def test_no_permission_can_approve_an_invalid_literal(value):
    with pytest.raises(ValueError):
        V1Protocol(allowed_text=value)


@pytest.mark.parametrize("flag", ["allow_enter", "allow_answer"])
def test_truthy_non_booleans_do_not_grant(flag):
    with pytest.raises(ValueError):
        config: dict[str, Any] = {flag: 1}
        V1Protocol(**config)


@pytest.mark.parametrize(
    "bad",
    [
        "Meet at 09:30 ",
        " Meet at 09:30",
        "Meet at 09:30\n",
        "Meet at 09:30\\n",
        "Meet at 09:30\r\n",
        "Meet at 09:30&#10;",
        "Meet at 09:30\u2028",
        "meet at 09:30",
        "Meet at 09:30</parameter><parameter>",
    ],
)
def test_type_must_match_in_full(bad):
    with pytest.raises(ValueError):
        _parse(V1Protocol(allowed_text="Meet at 09:30"), _block("type", "content", bad))


@pytest.mark.parametrize(
    "body",
    [
        DRAFT + ENTER,
        ENTER + CLICK,
        DRAFT + DRAFT,
        "note\n" + DRAFT,
        DRAFT.replace("content", "text"),
        DRAFT.replace('string="true"', 'string="false"'),
        DRAFT.replace("<function ", '<function extra="yes" '),
        DRAFT.replace(
            "</function>", '<parameter name="extra">a</parameter></function>'
        ),
        ENTER.replace("enter", "return"),
        ENTER.replace("enter", "cmd+enter"),
        ENTER.replace("enter", " enter "),
        ENTER.replace("enter", "Enter"),
        _block("send", "key", "enter"),
        CLICK.replace("125", "1000"),
    ],
)
def test_unrecognized_or_combined_actions_are_rejected(body):
    with pytest.raises(ValueError):
        _parse(V1Protocol(allowed_text="Meet at 09:30", allow_enter=True), body)


def test_plaintext_keeps_unicode_spacing_and_lf():
    answer = "  山水\nDesk 007  \n"
    request = _parse(V1Protocol(allow_answer=True), answer)
    assert isinstance(request, FinishAction)
    assert request.parameters.result == answer
    assert request.frame_id == FRAME.frame_id


@pytest.mark.parametrize(
    "body",
    [
        "",
        "  \n",
        "a" * 4097,
        "\ud800",
        "a\x00",
        "a\t",
        "a\r\n",
        "a\u200b",
        "a\u2028",
        "answer " + CLICK,
        CLICK + " note",
        DRAFT,
        ENTER,
        "<seed:tool_call",
        "&lt;seed:tool_call&gt;",
        "seed:tool_call",
        'function name="click"',
        "click(10,10)",
        '{"action":"type"}',
        "~~~json\n{}\n~~~",
        "\x60\x60\x60txt\nOK\n\x60\x60\x60",
    ],
)
def test_answer_mode_rejects_control_syntax_and_unsafe_text(body):
    with pytest.raises(ValueError):
        _parse(V1Protocol(allow_answer=True), body)


@pytest.mark.parametrize("body", [DRAFT, ENTER, "read", CLICK])
def test_broken_local_metadata_is_redacted(body):
    protocol = (
        V1Protocol(allow_answer=True)
        if body == "read"
        else V1Protocol(allowed_text="Meet at 09:30", allow_enter=True)
    )
    with pytest.raises(ValueError) as caught:
        _parse(protocol, body, action_id="private text")
    assert "private" not in str(caught.value)
    assert body not in str(caught.value)
    with pytest.raises(ValueError):
        _parse(protocol, body, observation=FRAME.model_copy(update={"pixel_width": -1}))


def test_reader_has_no_typing_or_submit_channel():
    with pytest.raises(ValueError):
        V1Protocol(allow_answer=True, allowed_text="input")
    with pytest.raises(ValueError):
        V1Protocol(allow_answer=True, allow_enter=True)


def test_response_length_limit_includes_the_complete_envelope():
    length = 4096 - len(_block("type", "content", "")) + 2
    limit = "x" * length
    body = _block("type", "content", limit).replace("\n", "")
    assert len(body) == 4096
    protocol = V1Protocol(allowed_text=limit)
    assert _parse(protocol, body).parameters.text == limit
    with pytest.raises(ValueError):
        _parse(protocol, " " + body)
    with pytest.raises(ValueError):
        V1Protocol(allowed_text=limit + "x")
