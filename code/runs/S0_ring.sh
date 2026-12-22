#!/bin/bash
# S0: one-dimensional ring, M = 120
set -e; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
into S0
$PY $CODE/bench1d.py 120 2 200000
