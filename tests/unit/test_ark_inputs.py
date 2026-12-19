"""Verify the exact ordered Ark batch offline with synthetic pixels only."""

import json
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from experiments.grounding.baseline import samples
from scripts import ark_inputs, test_api as smoke


def test_frozen_dev_cases_follow_the_three_unmodified_p0_controls():
    batch = ark_inputs.cases()
    assert len(batch) == ark_inputs.BATCH_SIZE
    assert [case.name for case in batch] == [
        "text",
        "image",
        "gui",
        "blue-square",
        "address",
        "new-tab",
        "back",
        "tags",
        "seven",
        "add",
        "save",
        "title",
        "sound",
        "ok",
    ]
    assert [case.instruction for case in batch[:3]] == [
        smoke.TEXT_PROMPT,
        smoke.IMAGE_PROMPT,
        smoke.GUI_PROMPT,
    ]
    assert batch[0].png is None
    assert batch[1].png == batch[2].png and batch[2].png is not None
    assert sha256(batch[2].png).hexdigest() == smoke.PNG_SHA256
    assert batch[2].observation is not None
    assert batch[2].observation.pixel_width == batch[2].observation.pixel_height == 64
    for case in batch[:3]:
        assert case.sample is None
        assert case.body()["messages"] == smoke._build_request(case.name)["messages"]


def test_batch_limits_are_in_final_bytes_only():
    for index, case in enumerate(ark_inputs.cases()):
        body = case.body()
        wire = ark_inputs.encode_request(index, body)
        assert set(body) == {"model", "messages", "stream"}
        assert json.loads(wire) == {
            "model": "doubao-seed-2-1-lite-260915",
            "stream": False,
            "messages": body["messages"],
            "max_completion_tokens": 512,
            "thinking": {"type": "disabled"},
        }


def test_dev_messages_contain_only_the_fixed_prompt_instruction_and_pixels():
    for case, sample in zip(
        ark_inputs.cases()[3:], samples.load_samples("dev"), strict=True
    ):
        assert case.sample == sample and case.observation == sample.observation
        assert case.instruction == sample.instruction
        system, user = case.body()["messages"]
        assert system == {"role": "system", "content": smoke.CLICK_PROMPT}
        assert set(user) == {"role", "content"} and user["role"] == "user"
        text, image = user["content"]
        assert text == {"type": "text", "text": sample.instruction}
        assert set(image) == {"type", "image_url"} and image["type"] == "image_url"
        url = image["image_url"]
        assert set(url) == {"url", "detail"} and url["detail"] == "high"
        prefix, encoded = url["url"].split(",", 1)
        assert prefix == "data:image/png;base64"
        assert b64decode(encoded, validate=True) == case.png
        assert case.png is not None
        with samples.render(sample) as original, Image.open(BytesIO(case.png)) as png:
            assert (png.size, png.mode, png.info) == (original.size, "RGB", {})
            assert png.tobytes() == original.tobytes()


@pytest.mark.parametrize("index", [-1, 14, True, 1.0, 2])
def test_image_cannot_be_sent_out_of_order_or_with_a_coerced_index(index):
    with pytest.raises(ValueError):
        ark_inputs.encode_request(index, ark_inputs.cases()[1].body())


@pytest.mark.parametrize(
    "patch",
    [
        {"model": "other"},
        {"stream": 0},
        {"messages": []},
        {"tools": []},
        {"max_completion_tokens": 512},
        {"thinking": {"type": "disabled"}},
        {"messages": [object()]},
    ],
)
def test_rejects_changed_or_prepopulated_request_fields(patch):
    with pytest.raises(ValueError):
        ark_inputs.encode_request(0, ark_inputs.cases()[0].body() | patch)


def test_does_not_reapprove_a_modified_body_at_send_time():
    case = ark_inputs.cases()[-1]
    body = case.body()
    body["messages"][1]["content"][1]["image_url"]["url"] += "private-canary"
    with pytest.raises(ValueError) as error:
        ark_inputs.encode_request(13, body)
    assert "private-canary" not in str(error.value)
    assert ark_inputs.encode_request(13, case.body())


def test_checks_rendered_pixels_against_the_frozen_manifest(monkeypatch):
    render = samples.render

    def substitute(sample):
        image = render(sample)
        if sample.sample_id == "ok":
            image.putpixel((0, 0), (0, 0, 0))
        return image

    monkeypatch.setattr(samples, "render", substitute)
    with pytest.raises(ValueError):
        ark_inputs.cases()


def test_checks_last_payload_before_releasing_even_the_first(monkeypatch):
    build = ark_inputs.Case.body

    def substitute(case):
        body = build(case)
        if case.name == "ok":
            body["messages"][1]["content"][0]["text"] = "other"
        return body

    monkeypatch.setattr(ark_inputs.Case, "body", substitute)
    with pytest.raises(ValueError):
        ark_inputs.cases()


def test_checks_frozen_system_prompt_before_returning_cases(monkeypatch):
    monkeypatch.setattr(smoke, "CLICK_PROMPT", "private-canary")
    with pytest.raises(ValueError) as error:
        ark_inputs.cases()
    assert "private-canary" not in str(error.value)


def test_checks_manifest_even_when_only_the_local_id_changes(
    monkeypatch, tmp_path: Path
):
    path = tmp_path / "manifest.json"
    path.write_bytes(samples.MANIFEST.read_bytes().replace(b'"address"', b'"changed"'))
    monkeypatch.setattr(samples, "MANIFEST", path)
    with pytest.raises(ValueError):
        ark_inputs.cases()


def test_preflight_rejects_changed_local_scoring_data(monkeypatch):
    dev = samples.load_samples("dev")
    changed = dev[0].model_copy(update={"target_bbox": (0, 0, 1, 1)})
    monkeypatch.setattr(samples, "load_samples", lambda split: (changed, *dev[1:]))
    with pytest.raises(ValueError):
        ark_inputs.cases()


def test_preflight_rejects_linked_image_even_with_approved_bytes(monkeypatch, tmp_path):
    linked = tmp_path / "image"
    linked.symlink_to(samples.SQUARE)
    monkeypatch.setattr(samples, "SQUARE", linked)
    with pytest.raises(ValueError):
        ark_inputs.cases()
