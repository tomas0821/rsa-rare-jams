#!/bin/bash
# Shared settings of the run scripts. PY: a Python with numpy, scipy and numba; THREADS: numba threads.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; CODE="$ROOT/code"
OUT="${OUT:-$ROOT/rerun}"     # output goes here, not into data/, so the archived runs are not overwritten
PY="${PY:-python3}"; export PYTHONPATH="$CODE" NUMBA_NUM_THREADS="${THREADS:-4}"
grid() { "$PY" -c "import numpy as np; print(','.join(f'{x:.5f}' for x in np.arange($1, $2 + 1e-9, $3)))"; }
into() { mkdir -p "$OUT/$1" && cd "$OUT/$1"; }
