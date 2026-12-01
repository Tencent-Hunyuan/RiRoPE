#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT:$ROOT/third_party/olmes${PYTHONPATH:+:$PYTHONPATH}"
exec python -m evaluation.run "$@"
