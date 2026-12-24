#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONPATH="$PWD/src:$PWD"
unset PYTEST_ADDOPTS PYTEST_PLUGINS
exec "${PYTHON:-python3.11}" -B -s -m pytest -q -p no:cacheprovider -rs --tb=short \
  tests/integration/test_desktop_window.py \
  tests/integration/test_single_step.py \
  tests/unit/test_action_parser.py \
  tests/unit/test_control.py \
  tests/unit/test_coordinates.py \
  tests/unit/test_desktop_session.py \
  tests/unit/test_grounding_metric.py \
  tests/unit/test_screenshot.py
