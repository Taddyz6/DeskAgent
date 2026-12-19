"""Check frozen synthetic inputs and independent Point-in-Box arithmetic."""

import json
import subprocess
import sys
from hashlib import sha256

import pytest

from deskagent.perception.coordinates import FrameCoordinates, Normalization
from deskagent.schemas import SCHEMA_VERSION
from deskagent.schemas.action import Point
from experiments.grounding.baseline.metric import Prediction, score
from experiments.grounding.baseline.samples import (
    MANIFEST,
    Sample,
    load_samples,
    render,
)
from scripts.test_api import run_offline


def _cli(*arguments: str) -> str:
    return subprocess.check_output(
        [sys.executable, "-m", "experiments.grounding.baseline", *arguments],
        text=True,
    )


def test_generate_rebuilds_disjoint_versioned_frames() -> None:
    """Duplicating an image or frame across splits must be visible."""
    seen: set[str] = set()
    frames: set[str] = set()
    fingerprints = {
        "dev": "d084994201af71316ee45a1e50cc0d671bfcede1fb2f8c63e56df684a7c8dd5f",
        "test": "7a5dcf97e29abcc6a9cea88c060dba6b1256a82721713ec4ede6a559abeb9e4a",
    }
    for split, count in (("dev", 11), ("test", 5)):
        first = _cli("generate", "--split", split)
        assert _cli("generate", "--split", split) == first
        manifest = json.loads(first)
        assert manifest["schema_version"] == SCHEMA_VERSION
        assert manifest["sample_version"] == "synthetic-v1"
        assert len(manifest["samples"]) == count
        # Lock both the recipes and their RGB content across clean checkouts.
        canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
        assert sha256(canonical.encode()).hexdigest() == fingerprints[split]
        for row in manifest["samples"]:
            assert row["split"] == split
            assert row["coordinate_space"] == "screenshot_pixels"
            assert row["rgb_sha256"] not in seen
            seen.add(row["rgb_sha256"])
            frame = row["observation"]
            assert frame["frame_id"] not in frames
            frames.add(frame["frame_id"])


def test_blue_square_matches_p0_image_and_replay() -> None:
    """The shared square and mapped center must remain in raw frame pixels."""

    sample = next(s for s in load_samples("dev") if s.sample_id == "blue-square")
    click = run_offline("gui")["result"]
    assert (click["x"], click["y"]) == (500, 500)
    assert sample.target_bbox == (24, 24, 40, 40)
    frame = sample.observation
    assert (frame.pixel_width, frame.pixel_height) == (64, 64)
    assert frame.capture_transform is None
    point = FrameCoordinates(frame).convert(
        Point(x=click["x"], y=click["y"]),
        Normalization(lower=0, upper=1000, denominator=1000),
        "screenshot_pixels",
        current=frame,
    )
    mock = json.loads(MANIFEST.with_name("mock.json").read_text(encoding="utf-8"))
    row = next(r for r in mock["dev"] if r["sample_id"] == sample.sample_id)
    assert Prediction.model_validate(row).point == point == Point(x=32, y=32)
    with render(sample) as image:
        assert image.size == (64, 64)
        blue = {
            (x, y)
            for x in range(64)
            for y in range(64)
            if image.getpixel((x, y)) == (0, 0, 255)
        }
        assert blue == {(x, y) for x in range(24, 40) for y in range(24, 40)}


@pytest.mark.parametrize("bbox", [(1, 1, 1, 2), (-1, 0, 1, 2), (0, 0, 64, 65)])
def test_invalid_ground_truth_rejected(bbox: tuple[int, int, int, int]) -> None:
    """Invalid boxes cannot silently change the denominator."""

    sample = next(s for s in load_samples("dev") if s.sample_id == "blue-square")
    with pytest.raises(ValueError):
        Sample.model_validate({**sample.model_dump(), "target_bbox": bbox})


def test_dev_replay_matches_hand_counts_and_includes_both_kinds_of_missing() -> None:
    """A denominator based on supplied predictions would lose the Tags row."""
    report = json.loads(_cli("score"))
    assert report["split"] == "dev"
    assert report["overall"] == {
        "hits": 5,
        "total": 11,
        "accuracy": 5 / 11,
        "failures": {"miss": 3, "missing": 2, "parse_error": 1},
    }
    assert report["outcomes"] == {
        "blue-square": "hit",
        "address": "hit",
        "new-tab": "miss",
        "back": "hit",
        "tags": "missing",
        "seven": "miss",
        "add": "hit",
        "save": "miss",
        "title": "parse_error",
        "sound": "hit",
        "ok": "missing",
    }
    for group, expected in (
        (
            "by_app",
            {
                "P0": (1, 1),
                "Chrome": (1, 2),
                "Finder": (1, 2),
                "Calculator": (1, 2),
                "TextEdit": (0, 2),
                "System": (1, 2),
            },
        ),
        ("by_size", {"small": (1, 3), "medium": (2, 4), "large": (2, 4)}),
        (
            "by_control",
            {
                "button": (1, 4),
                "icon": (1, 2),
                "input": (1, 2),
                "checkbox": (1, 2),
                "square": (1, 1),
            },
        ),
    ):
        assert {
            key: (row["hits"], row["total"]) for key, row in report[group].items()
        } == expected
    assert report["sample_version"] == "synthetic-v1"
    assert report["model_version"] == "mock-hand-v1"
    assert report["scoring_ms"] >= 0
    assert report["api_latency_ms"] is None
    assert report["api_calls"] == report["cost_cny"] == 0
    assert report["cost_source"] and report["timing_source"]


@pytest.mark.parametrize(
    "x,y,expected",
    [
        (32, 32, "hit"),
        (24, 24, "hit"),
        (39.999, 39.999, "hit"),
        (23.999, 32, "miss"),
        (32, 23.999, "miss"),
        (40, 32, "miss"),
        (32, 40, "miss"),
        (40, 40, "miss"),
        (0, 0, "miss"),
        (-1, 32, "outside_frame"),
        (32, 64, "outside_frame"),
    ],
)
def test_unrounded_half_open_pixels(x: float, y: float, expected: str) -> None:
    """Compare raw subpixel points without rounding or clamping."""

    prediction = Prediction(
        sample_id="blue-square",
        coordinate_space="screenshot_pixels",
        frame_id="synthetic-v1-blue-square",
        point=Point(x=x, y=y),
    )
    report = score("dev", [prediction], model_version="boundary")
    assert report.outcomes["blue-square"] == expected
    assert report.overall.total == 11
    assert report.overall.failures["missing"] == 10


def test_predictions_cannot_supply_the_denominator_or_rebind_frames() -> None:
    """Reordered, missing and stale predictions must not inflate accuracy."""

    stale = Prediction(
        sample_id="blue-square",
        coordinate_space="screenshot_pixels",
        frame_id="another",
        point=Point(x=32, y=32),
    )
    error = Prediction(
        sample_id="save",
        coordinate_space="screenshot_pixels",
        frame_id="synthetic-v1-save",
        point=None,
        parse_failed=True,
    )
    report = score("dev", [error, stale], model_version="step-replay")
    assert report.overall.failures == {"wrong_frame": 1, "missing": 9, "parse_error": 1}
    assert report.overall.accuracy == 0
    assert report.by_app["P0"].failures == {"wrong_frame": 1}
    assert report.by_size["medium"].failures == {
        "wrong_frame": 1,
        "missing": 2,
        "parse_error": 1,
    }
    assert score("test", [], model_version="empty").overall.failures == {"missing": 5}
    with pytest.raises(ValueError):
        score("dev", [stale, stale], model_version="duplicate")
    with pytest.raises(ValueError):
        score("test", [stale], model_version="cross-split")


@pytest.mark.parametrize(
    "override",
    [
        {"coordinate_space": "model_pixels"},
        {"coordinate_space": "desktop_logical"},
        {"coordinate_space": "normalized_1000"},
        {"point": {"x": float("nan"), "y": 32}},
        {"point": {"x": 32, "y": "32"}},
        {"parse_failed": True},
        {"unexpected": "field"},
    ],
)
def test_ambiguous_prediction_rejected(override: dict[str, object]) -> None:
    """Only well-formed screenshot points or explicit failures enter scoring."""

    row = {
        "sample_id": "blue-square",
        "frame_id": "synthetic-v1-blue-square",
        "coordinate_space": "screenshot_pixels",
        "point": {"x": 32, "y": 32},
    }
    with pytest.raises(ValueError):
        Prediction.model_validate({**row, **override})


def test_holdout_replay_cannot_pool_dev_scores() -> None:
    """The independent frozen split has five different targets."""
    report = json.loads(_cli("score", "--split", "test"))
    assert report["split"] == "test"
    assert report["overall"] == {
        "hits": 3,
        "total": 5,
        "accuracy": 0.6,
        "failures": {"miss": 1, "parse_error": 1},
    }
    assert report["outcomes"] == {
        "history": "hit",
        "search": "miss",
        "clear": "hit",
        "wrap": "parse_error",
        "help": "hit",
    }


def test_unlabelled_points_cannot_assume_screenshot_units() -> None:
    """A model-space point can numerically coincide with a valid screenshot point."""
    with pytest.raises(ValueError):
        Prediction.model_validate(
            {
                "sample_id": "blue-square",
                "frame_id": "synthetic-v1-blue-square",
                "point": {"x": 32, "y": 32},
            }
        )
