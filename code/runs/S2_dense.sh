#!/bin/bash
# S2: dense side of the tilted ensemble, L = 16-256
set -e; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
into S2; export NSAMP=2000
run() { $PY $CODE/mis.py $1 $3 $2 "$(grid $4 $5 $6)"; }
run 16  random 200000 0.60 1.00 0.025
run 24  random 150000 0.65 1.00 0.025
run 32  random 100000 0.68 0.96 0.02
run 48  random  80000 0.72 0.92 0.0125
run 64  random  60000 0.74 0.90 0.01
run 64  checker 60000 0.74 0.90 0.01
run 96  random  40000 0.77 0.88 0.00625
run 128 random  40000 0.78 0.87 0.005
run 128 checker 40000 0.78 0.87 0.005
run 192 random  30000 0.795 0.86 0.0033
run 192 checker 20000 0.795 0.86 0.0033
run 256 random  25000 0.80 0.855 0.0025
SEEDX=1 run 256 checker 40000 0.80 0.855 0.0025
SEEDX=2 run 192 checker 40000 0.795 0.86 0.0033
SEEDX=1 run 192 random  40000 0.795 0.86 0.0033
