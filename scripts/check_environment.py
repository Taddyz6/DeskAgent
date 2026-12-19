"""Print the current interpreter's read-only DeskAgent Doctor report as JSON."""

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    """Run Doctor directly from this checkout, including before editable install."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-input-monitoring",
        action="store_true",
        help="preflight input monitoring for a planned global listener",
    )
    parser.add_argument(
        "--check-baseline-imports",
        action="store_true",
        help="test imports of exact releases verified in the Intel baseline",
    )
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from deskagent.diagnostics import collect_environment

    report = collect_environment(
        check_input_monitoring=args.check_input_monitoring,
        check_baseline_imports=args.check_baseline_imports,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
