#!/bin/bash
# S6: RSA against the flat ensemble at matched density
set -e; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
into S6
for a in "100 3000" "60 6000"; do
  $PY $CODE/s6_edwards.py rsa    $a "$(grid -3.3 1.5 0.15)"
  $PY $CODE/s6_edwards.py static $a "$(grid -2.8 2.5 0.15)"
done
INIT=checker SEEDX=0 $PY $CODE/s6_edwards.py rsa    100 6000 0.75,0.90,1.05,1.20,1.35,1.50
INIT=checker SEEDX=0 $PY $CODE/s6_edwards.py static 100 6000 1.70,1.85,2.00,2.15,2.30,2.45
for x in 1 2 3 4; do
  INIT=checker SEEDX=$x $PY $CODE/s6_edwards.py rsa    100 6000 0.75,0.78,0.80,0.82,0.84,0.86,0.88,0.90,1.05,1.20,1.35,1.50
  INIT=checker SEEDX=$x $PY $CODE/s6_edwards.py static 100 6000 1.70,1.72,1.74,1.76,1.78,1.80,1.82,1.85,2.00,2.15,2.30,2.45
done
for x in 1 2; do
  SEEDX=$x $PY $CODE/s6_edwards.py rsa    60 6000 0.78,0.80,0.82,0.84,0.86,0.88
  SEEDX=$x $PY $CODE/s6_edwards.py static 60 6000 1.70,1.72,1.74,1.76,1.78,1.80,1.82
done
