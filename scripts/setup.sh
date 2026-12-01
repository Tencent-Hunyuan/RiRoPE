#!/usr/bin/env bash
# Install the shared training/evaluation environment from the committed lock.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHECK_ARGS=()
if [[ $# == 1 && "$1" == --skip-gpu-check ]]; then
  CHECK_ARGS+=(--skip-gpu-check)
elif (( $# )); then
  echo "Usage: bash scripts/setup.sh [--skip-gpu-check]" >&2
  exit 2
fi
command -v pixi >/dev/null || { echo "Install Pixi, then run this script again." >&2; exit 1; }
NVCC_BIN="${CUDA_HOME:+$CUDA_HOME/bin/}nvcc"
command -v "$NVCC_BIN" >/dev/null || { echo "CUDA nvcc is required to compile FlashAttention; set CUDA_HOME or PATH before installation." >&2; exit 1; }
command -v "${CXX:-c++}" >/dev/null || { echo "A C++ compiler is required; set CXX or install c++." >&2; exit 1; }
export PYTHONNOUSERSITE=1
source "$ROOT/scripts/activate.sh"
pixi install --locked --manifest-path "$ROOT/pyproject.toml"
pixi run --locked --manifest-path "$ROOT/pyproject.toml" check "${CHECK_ARGS[@]}"
printf 'Run training and evaluation with: pixi run train / pixi run eval\n'
