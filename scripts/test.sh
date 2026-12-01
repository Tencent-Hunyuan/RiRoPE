#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONNOUSERSITE=1
export LITELLM_LOCAL_MODEL_COST_MAP=True
# The same subprocess bootstrap used by OLMES is needed by the code executor.
export PYTHONPATH="$ROOT/evaluation/bootstrap:$ROOT:$ROOT/third_party/olmes"
exec python -m pytest -q "$@"
