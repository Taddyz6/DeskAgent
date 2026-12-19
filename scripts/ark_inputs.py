"""Build the single authorized Ark batch from checked-in synthetic inputs."""

import json
from base64 import b64decode, b64encode
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from typing import TYPE_CHECKING, Any

from deskagent.schemas import SCHEMA_VERSION, Observation
from experiments.grounding.baseline import samples

if TYPE_CHECKING:
    # The repository mypy command treats scripts/ as a source root.
    import test_api as smoke
else:
    from scripts import test_api as smoke

MODEL = "doubao-seed-2-1-lite-260915"
OUTPUT_BOUND = 512
_MANIFEST_SHA256 = "d6484c70d12f96a02fcc41453ba061c1b7788cb5cce1c5eafeddbcd9ef215433"
_DEV_SHA256 = "d084994201af71316ee45a1e50cc0d671bfcede1fb2f8c63e56df684a7c8dd5f"
# Final bytes including model, limits, prompts and PNGs. Approval is positional.
_REQUEST_SHA256 = (
    "8d2e3645234154be64535ca51640a40a30403feb3a1c1a9840d6752149b47db6",
    "73c3e35fe3806aed0b009db39f59ad3000c444988cd73eefa85ea73b4a16dac5",
    "d72796704b828b4b6fd4143b95b2977794a7ad2d5564ab45215202caffd62f3a",
    "cbaca5524d55160e48236de067414b7c1580485ac1af9df73f94f83488e70e9b",
    "f779e8cff82f0547b30f2b67756f7fea72f775daa7bfdce71c69c077f3760ccd",
    "16d17d87e2d9052d0fc21e0b1e68f9f65efa9373d82ed751f6daa3ee892cf185",
    "54d9cab5a115b79106fe2c9d5188a480978b5aceef3a71d9e09b83114ad80872",
    "bd24ec7e335d34f4158a980bc43661f9abc108e1ae94206333ef6a4384aa39e0",
    "6f5f320ffe1f62136b32acf7db69af28d1f655596b162d41aa2073b9f52d269c",
    "55c8d2673bfbc6b686ae61bb63d5ce519a469d5aca744ced1e2e43ff01bd7fb7",
    "21b53ab12e26b280e170cba6b069a3fd41f3b26f7f0039e076688245a66a608f",
    "e65b504f978b7c201d04f05370a9314321f3525ddf66b960515a81329417f511",
    "a6b57ea2cb4c5c72031029f3b8784d3557d6c78d7f50f66afa526b07e8653ab5",
    "e268def8309762829b52eb732f8d1fd23b1df505cc18f4388960300c1b904c83",
)
BATCH_SIZE = len(_REQUEST_SHA256)


@dataclass(frozen=True, repr=False)
class Case:
    """One local case. Scoring data and frame identity stay outside the request."""

    name: str
    instruction: str
    png: bytes | None = None
    observation: Observation | None = None
    sample: samples.Sample | None = None

    def body(self) -> dict[str, Any]:
        """Construct a fresh non-streaming Chat body before applying batch limits."""
        messages: list[dict[str, Any]] = []
        if self.observation is not None:
            messages.append({"role": "system", "content": smoke.CLICK_PROMPT})
        content: str | list[dict[str, Any]] = self.instruction
        if self.png is not None:
            url = "data:image/png;base64," + b64encode(self.png).decode("ascii")
            content = [
                {"type": "text", "text": self.instruction},
                {"type": "image_url", "image_url": {"url": url, "detail": "high"}},
            ]
        messages.append({"role": "user", "content": content})
        return {"model": MODEL, "stream": False, "messages": messages}


def _canonical(data: dict[str, Any]) -> bytes:
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")


def _dev_cases() -> list[Case]:
    # Match the P2-GATE expanded manifest on the very frames encoded for upload.
    dev = []
    rows = []
    for sample in samples.load_samples("dev"):
        frame = sample.observation
        with samples.render(sample) as image, BytesIO() as buffer:
            rows.append(
                {
                    **sample.model_dump(),
                    "observation": frame.model_dump(exclude_none=True),
                    "rgb_sha256": sha256(image.tobytes()).hexdigest(),
                }
            )
            image.save(buffer, format="PNG")
            png = buffer.getvalue()
        dev.append(Case(sample.sample_id, sample.instruction, png, frame, sample))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "sample_version": samples.SAMPLE_VERSION,
        "samples": rows,
    }
    if sha256(_canonical(manifest)).hexdigest() != _DEV_SHA256:
        raise ValueError("unexpected development split")
    return dev


def cases() -> tuple[Case, ...]:
    """Check the entire frozen batch before the first request can be issued."""
    try:
        for path in (samples.MANIFEST, samples.SQUARE):
            if path.resolve(strict=True) != path.absolute() or not path.is_file():
                raise ValueError("invalid fixture path")
        if sha256(samples.MANIFEST.read_bytes()).hexdigest() != _MANIFEST_SHA256:
            raise ValueError("unexpected manifest")
        png = b64decode(samples.SQUARE.read_bytes().strip(), validate=True)
        if sha256(png).hexdigest() != smoke.PNG_SHA256:
            raise ValueError("unexpected fixture")
        dev = _dev_cases()
    except (OSError, ValueError, RuntimeError) as exc:
        raise ValueError("invalid batch inputs") from exc
    square = Observation(
        frame_id="p0",
        image_ref="square",
        display_id="synthetic",
        pixel_width=64,
        pixel_height=64,
        logical_width=64,
        logical_height=64,
        origin_x=0,
        origin_y=0,
        captured_at=0,
        capture_ms=0,
    )
    batch = (
        Case("text", smoke.TEXT_PROMPT),
        Case("image", smoke.IMAGE_PROMPT, png),
        Case("gui", smoke.GUI_PROMPT, png, square),
        *dev,
    )
    if len(batch) != BATCH_SIZE:
        raise ValueError("unexpected batch size")
    for index, case in enumerate(batch):
        encode_request(index, case.body())
    return batch


def encode_request(index: int, body: dict[str, Any]) -> bytes:
    """Return only approved bytes for this zero-based slot, or raise ValueError."""
    if (
        type(index) is not int
        or not 0 <= index < BATCH_SIZE
        or type(body) is not dict
        or body.keys() != {"model", "messages", "stream"}
        or type(body["messages"]) is not list
    ):
        raise ValueError("invalid batch request")
    payload = {
        **body,
        "thinking": {"type": "disabled"},
        "max_completion_tokens": OUTPUT_BOUND,
    }
    try:
        wire = _canonical(payload)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("invalid batch request") from exc
    if sha256(wire).hexdigest() != _REQUEST_SHA256[index]:
        raise ValueError("unexpected batch request")
    return wire
