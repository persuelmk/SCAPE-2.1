#!/usr/bin/env bash
set -euo pipefail
SCAPE2_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${SCAPE2_PYTHON:-$(command -v python3 || command -v python)}"
export PYTHONPATH="$SCAPE2_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
exec "$PY" -m scape2.cli "$@"
