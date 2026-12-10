#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
export MPLBACKEND=Agg
python=python3
if [[ -x .venv/bin/python ]]; then
    python=.venv/bin/python
fi
exec "${SCIDDICA_PYTHON:-$python}" -Bu -m sciddica_ss3.final "$@"
