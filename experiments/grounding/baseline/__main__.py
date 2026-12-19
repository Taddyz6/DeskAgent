"""Rebuild or score the P2 synthetic grounding fixtures from the repository root."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from deskagent.schemas import SCHEMA_VERSION
from experiments.grounding.baseline.metric import Prediction, score
from experiments.grounding.baseline.samples import SAMPLE_VERSION, Split, generate


def _replay(split: Split) -> dict[str, object]:
    data = json.loads(Path(__file__).with_name("mock.json").read_text(encoding="utf-8"))
    if (
        data.get("schema_version") != SCHEMA_VERSION
        or data.get("sample_version") != SAMPLE_VERSION
    ):
        raise ValueError("incompatible mock predictions")
    predictions = [Prediction.model_validate(row) for row in data[split]]
    report = score(split, predictions, model_version=data["model_version"])
    return {
        **asdict(report),
        "mode": "mock",
        "timing_source": "perf_counter_ns, scoring only",
        "api_latency_ms": None,
        "api_calls": 0,
        "cost_cny": 0,
        "cost_source": "offline fixture, no API calls",
    }


def main() -> None:
    """Emit one split as JSON without writing images or contacting a provider."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "score"))
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    args = parser.parse_args()
    result = generate(args.split) if args.command == "generate" else _replay(args.split)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
