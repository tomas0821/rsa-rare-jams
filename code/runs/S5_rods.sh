#!/bin/bash
# S5: straight rods, k = 2 and 8 (appendix B)
set -e; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
into S5
run() { $PY $CODE/ldrsa2.py rex $1 $2 $3 $4 "$(grid $5 $6 0.5)"; }
run 32  2 20000 random  -2 6
run 64  2 10000 random  -2 6
run 64  2 10000 aligned -2 6
run 32  8 20000 random  -2 4
run 64  8  6000 random  -2 4
run 64  8  6000 aligned -2 4
run 128 8  3000 random  -2 4
run 128 8  3000 aligned 2.5 4
