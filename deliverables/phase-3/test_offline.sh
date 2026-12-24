#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONPATH="$PWD/src:$PWD"
unset PYTEST_ADDOPTS PYTEST_PLUGINS
exec "${PYTHON:-python3.11}" -B -s -m pytest -q -p no:cacheprovider -rs --tb=short \
  tests/integration/test_react_loop.py \
  tests/integration/test_p3_assembly.py \
  tests/integration/test_p3_preflight.py \
  tests/integration/test_p3_protocol.py \
  tests/integration/test_p3_terminal.py \
  tests/integration/test_v1_tasks.py
