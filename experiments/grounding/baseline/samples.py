"""Load the frozen P2 recipes and reproduce their synthetic RGB frames in memory."""

import json
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Literal, Self

from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field, model_validator

from deskagent.schemas import SCHEMA_VERSION, Observation

Split = Literal["dev", "test"]
SAMPLE_VERSION = "synthetic-v1"
MANIFEST = Path(__file__).with_name("manifest.json")
SQUARE = MANIFEST.parents[3] / "tests/fixtures/api_smoke/blue_square.png.b64"


class Sample(BaseModel):
    """One programmatic target in a fixed screenshot, never a human annotation."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    sample_id: str = Field(pattern=r"^[a-z0-9-]{1,48}$")
    split: Split
    app: Literal["Chrome", "Finder", "Calculator", "TextEdit", "System", "P0"]
    control: Literal["button", "icon", "input", "checkbox", "square"]
    label: str = ""
    instruction: str = Field(pattern=r"\S")
    target_bbox: tuple[int, int, int, int]
    source: Literal["api_smoke", "synthetic-layout"] = "synthetic-layout"
    coordinate_space: Literal["screenshot_pixels"] = "screenshot_pixels"

    @property
    def observation(self) -> Observation:
        """Bind a stable image handle and an identity transform to this replay."""
        width, height = (256, 144) if self.split == "dev" else (320, 176)
        if self.source == "api_smoke":
            width = height = 64
        key = f"{SAMPLE_VERSION}-{self.sample_id}"
        return Observation(
            frame_id=key,
            image_ref=f"rgb-{key}",
            display_id="synthetic",
            pixel_width=width,
            pixel_height=height,
            logical_width=width,
            logical_height=height,
            origin_x=0,
            origin_y=0,
            captured_at=0,
            capture_ms=0,
            active_app=self.app,
        )

    @model_validator(mode="after")
    def check_geometry(self) -> Self:
        """Reject empty boxes and annotations outside the raw frame."""
        left, top, right, bottom = self.target_bbox
        frame = self.observation
        if not (
            0 <= left < right <= frame.pixel_width
            and 0 <= top < bottom <= frame.pixel_height
        ):
            raise ValueError("invalid target box")
        return self


def load_samples(split: Split) -> tuple[Sample, ...]:
    """Select a whole split only after checking the version and global identities."""
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if (
        data.get("schema_version") != SCHEMA_VERSION
        or data.get("sample_version") != SAMPLE_VERSION
        or data.get("coordinate_space") != "screenshot_pixels"
    ):
        raise ValueError("incompatible grounding manifest")
    samples = tuple(
        Sample.model_validate({**row, "target_bbox": tuple(row["target_bbox"])})
        for row in data["samples"]
    )
    if len({s.sample_id for s in samples}) != len(samples):
        raise ValueError("duplicate sample id")
    selected = tuple(s for s in samples if s.split == split)
    if not selected:
        raise ValueError("empty or unknown split")
    return selected


def render(sample: Sample) -> Image.Image:
    """Return a fresh RGB image for sample.observation.image_ref without disk output."""
    if sample.source == "api_smoke":
        png = b64decode(SQUARE.read_bytes().strip(), validate=True)
        with Image.open(BytesIO(png)) as original:
            return original.convert("RGB")

    frame = sample.observation
    size = (frame.pixel_width, frame.pixel_height)
    image = Image.new("RGB", size, "#f2f4f7")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default_imagefont()
    ink = "#173653"
    if sample.split == "dev":
        draw.rectangle((0, 0, size[0] - 1, 31), fill=ink)
    else:
        draw.rectangle((0, 0, 87, size[1] - 1), fill=ink)
    draw.text((10, 10), sample.app, font=font, fill="white")

    left, top, right, bottom = sample.target_bbox
    fill = "#bfdbfe" if sample.control in ("button", "icon") else "white"
    # Pillow's rectangle includes the last pixel, while the manifest excludes it.
    draw.rectangle((left, top, right - 1, bottom - 1), fill=fill, outline=ink)
    x = (left + right - 6 * len(sample.label)) // 2
    if sample.control == "checkbox":
        x = right + 5
    elif sample.control == "input":
        x = left + 5
    draw.text((x, (top + bottom - 11) // 2), sample.label, font=font, fill=ink)
    return image


def generate(split: Split) -> dict[str, object]:
    """Expand recipes into a replay manifest with portable uncompressed RGB hashes."""
    rows = []
    for sample in load_samples(split):
        with render(sample) as image:
            rows.append(
                {
                    **sample.model_dump(),
                    "observation": sample.observation.model_dump(exclude_none=True),
                    "rgb_sha256": sha256(image.tobytes()).hexdigest(),
                }
            )
    return {
        "schema_version": SCHEMA_VERSION,
        "sample_version": SAMPLE_VERSION,
        "samples": rows,
    }
