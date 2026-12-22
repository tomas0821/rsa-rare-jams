#!/bin/bash
# S3: sparse side (hysteresis, disordered branch, umbrella windows)
set -e; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
into S3; export NSAMP=1000; cp "$ROOT/data/S3/s_table.txt" .   # rho(s) of an L = 20 tilt scan, sets the local tilts
for k in random code; do
  $PY $CODE/mis5.py 20 80000 "$(grid -3.8 -2.9 0.05)" $k
  $PY $CODE/mis5.py 40 20000 "$(grid -3.8 -2.9 0.05)" $k
  $PY $CODE/mis5.py 80 20000 "$(grid -3.8 -2.9 0.05)" $k
done
$PY $CODE/mis5.py 100 6000 "$(grid -3.6 0.0 0.1)" random
export STABLE="$PWD/s_table.txt"
for st in ordered random; do
  $PY $CODE/umbrella.py 20 40000 $st 60 0.1
  $PY $CODE/umbrella.py 40 30000 $st 100 0.03
done
$PY $CODE/umbrella.py 80 12000 ordered 200 0.008
into S3/sparse
for st in ordered random; do
  $PY $CODE/umbrella.py 40 60000 $st 25 0.03 320 420
  $PY $CODE/umbrella.py 80 20000 $st 48 0.008 1280 1670
done
NSAMP=2000 $PY $CODE/umbrella.py 80 100000 random 48 0.008 1280 1670
