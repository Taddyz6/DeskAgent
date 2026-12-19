"""Frame identity and the geometry needed to interpret model coordinates."""

from typing import Self

from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from ._base import Count, Description, Identifier, Milliseconds, Record


class PixelCrop(Record):
    x: Count
    y: Count
    width: PositiveInt
    height: PositiveInt


class LogicalBounds(Record):
    x: float
    y: float
    width: PositiveFloat
    height: PositiveFloat


class CaptureTransform(Record):
    """Crop in raw pixels, resize to the inner image, then pad in model pixels."""

    crop: PixelCrop
    model_width: PositiveInt
    model_height: PositiveInt
    pad_left: Count = 0
    pad_right: Count = 0
    pad_top: Count = 0
    pad_bottom: Count = 0

    @model_validator(mode="after")
    def check_nonempty_content(self) -> Self:
        if self.pad_left + self.pad_right >= self.model_width:
            raise ValueError("horizontal padding consumes the model image")
        if self.pad_top + self.pad_bottom >= self.model_height:
            raise ValueError("vertical padding consumes the model image")
        return self


class Observation(Record):
    frame_id: Identifier
    image_ref: Identifier
    display_id: Identifier
    pixel_width: PositiveInt
    pixel_height: PositiveInt
    logical_width: PositiveFloat
    logical_height: PositiveFloat
    origin_x: float
    origin_y: float
    captured_at: float = Field(ge=0, description="Wall-clock Unix timestamp in seconds")
    capture_ms: Milliseconds
    capture_transform: CaptureTransform | None = None
    active_app: Description | None = None
    window_id: Identifier | None = None
    window_bounds: LogicalBounds | None = None

    @model_validator(mode="after")
    def check_crop_fits_frame(self) -> Self:
        if self.capture_transform is not None:
            crop = self.capture_transform.crop
            if (
                crop.x + crop.width > self.pixel_width
                or crop.y + crop.height > self.pixel_height
            ):
                raise ValueError("crop extends beyond the raw frame")
        return self
