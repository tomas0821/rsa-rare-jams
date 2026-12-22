#!/bin/bash
# S4: flat ensemble (maximal hard-core model), dense and sparse sides
set -e; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
into S4; export NSAMP=2000
run() { $PY $CODE/static_mis.py $1 $3 $2 "$(grid $4 $5 $6)"; }
run 16  random  40000 1.2  2.2  0.05
run 32  random  40000 1.3  2.1  0.04
run 64  random  30000 1.45 1.95 0.025
run 64  checker 30000 1.45 1.95 0.025
run 128 random  20000 1.55 1.85 0.0125
run 128 checker 20000 1.55 1.85 0.0125
run 256 random  10000 1.62 1.78 0.008
for L in 20 40 80; do for k in random code; do run $L $k 20000 -4.0 -2.5 0.05; done; done
