"""Run a fixed synthetic rehearsal, independent of the V1 benchmark denominator."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.evaluators.v1.checks import V1Evaluator
from benchmarks.preflight.host import Preflight
from benchmarks.tasks.v1.catalog import TASKS


def rehearse(name: str, lock: Path) -> dict[str, object]:
    """Inspect the final state externally once the exclusive turn is over."""
    host = Preflight(TASKS[name], lock)
    try:
        task = host.run()
        verdict = V1Evaluator(host.surface.facts, host.last_frame).evaluate(task)
        return {
            "task": name,
            "status": task.status,
            "verdict": verdict,
            "steps": task.current_step,
            "local_attempts": task.api_calls,
            "local_replies": host.chat.count,
            "simulated_inputs": host.inputs,
            "released": not host.desktop.held
            and not host.images
            and host.grant() is None,
            "errors": task.errors,
        }
    finally:
        host.close()


def main() -> int:
    """Exercise the five local scripts without accepting arbitrary input."""
    with TemporaryDirectory() as folder:
        lock = Path(folder).resolve() / "locks" / "synthetic.lock"
        results = [rehearse(name, lock) for name in TASKS]
    print(json.dumps({"mode": "scripted-preflight-v1", "results": results}))
    return int(
        any(
            r["verdict"] != "PASS"
            or not r["released"]
            or r["local_attempts"] != r["local_replies"]
            for r in results
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
