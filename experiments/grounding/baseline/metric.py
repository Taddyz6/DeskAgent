"""Score one complete frozen split without invoking a predictor or a desktop."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from deskagent.schemas import SCHEMA_VERSION
from deskagent.schemas.action import Point
from experiments.grounding.baseline.samples import (
    SAMPLE_VERSION,
    Sample,
    Split,
    load_samples,
)


class Prediction(BaseModel):
    """A local scoring row. Keep the actual frame ID when recording a point."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    sample_id: str = Field(min_length=1, max_length=48)
    frame_id: str = Field(min_length=1, max_length=128)
    coordinate_space: Literal["screenshot_pixels"]
    point: Point | None
    parse_failed: bool = False

    @model_validator(mode="after")
    def check_parse_failure(self) -> Self:
        """An unsuccessful parse cannot supply an eligible point."""
        if self.parse_failed and self.point is not None:
            raise ValueError("parse failure with a point")
        return self


@dataclass(frozen=True)
class Summary:
    """Point-in-Box numerator, denominator and mutually exclusive failure counts."""

    hits: int
    total: int
    accuracy: float
    failures: dict[str, int]


@dataclass(frozen=True)
class Report:
    """One split with audit rows, marginal strata and local scoring time."""

    model_version: str
    split: Split
    overall: Summary
    by_app: dict[str, Summary]
    by_control: dict[str, Summary]
    by_size: dict[str, Summary]
    outcomes: dict[str, str]
    scoring_ms: float
    sample_version: str = SAMPLE_VERSION
    schema_version: str = SCHEMA_VERSION


def _classify(sample: Sample, prediction: Prediction | None) -> str:
    if prediction is None:
        return "missing"
    frame = sample.observation
    if prediction.frame_id != frame.frame_id:
        return "wrong_frame"
    if prediction.parse_failed:
        return "parse_error"
    point = prediction.point
    if point is None:
        return "missing"
    if not (0 <= point.x < frame.pixel_width and 0 <= point.y < frame.pixel_height):
        return "outside_frame"
    left, top, right, bottom = sample.target_bbox
    if left <= point.x < right and top <= point.y < bottom:
        return "hit"
    return "miss"


def _size(sample: Sample) -> str:
    left, top, right, bottom = sample.target_bbox
    short_side = min(right - left, bottom - top)
    if short_side < 16:
        return "small"
    return "medium" if short_side < 32 else "large"


def _summarize(outcomes: Iterable[str]) -> Summary:
    counts = Counter(outcomes)
    total = counts.total()
    hits = counts.pop("hit", 0)
    return Summary(hits, total, hits / total, dict(counts))


def score(
    split: Split, predictions: Iterable[Prediction], *, model_version: str
) -> Report:
    """Score raw screenshot points against all samples, even when rows are absent.

    Unknown or duplicated IDs make the run ambiguous and reject the input.
    Missing points, failed parses and points from another frame count as failures.
    Supply already collected predictions to exclude inference from scoring time.
    """
    samples = load_samples(split)
    rows = tuple(predictions)
    start = perf_counter_ns()
    by_id = {row.sample_id: row for row in rows}
    if len(by_id) != len(rows) or by_id.keys() - {s.sample_id for s in samples}:
        raise ValueError("duplicate or unknown prediction id")
    if not model_version.strip():
        raise ValueError("missing model version")

    outcomes = {s.sample_id: _classify(s, by_id.get(s.sample_id)) for s in samples}

    def group(key: Callable[[Sample], str]) -> dict[str, Summary]:
        buckets: dict[str, list[str]] = defaultdict(list)
        for sample in samples:
            buckets[key(sample)].append(outcomes[sample.sample_id])
        return {name: _summarize(values) for name, values in buckets.items()}

    return Report(
        model_version=model_version,
        split=split,
        overall=_summarize(outcomes.values()),
        by_app=group(lambda s: s.app),
        by_control=group(lambda s: s.control),
        by_size=group(_size),
        outcomes=outcomes,
        scoring_ms=(perf_counter_ns() - start) / 1_000_000,
    )
