#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.local-tools/matplotlib"
python=/usr/bin/python3
if [[ -x .venv/bin/python ]]; then
    python="$PWD/.venv/bin/python"
fi
if [[ $# -eq 0 ]]; then
    set -- run
fi
exec "${RAVAFLOW_PYTHON:-$python}" -Bu -m ravaflow.final "$@"
