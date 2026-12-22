#!/bin/bash
# TM: transfer matrix of the flat ensemble on strips; W = 22 needs about 7 GB of memory
set -e; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
into TM; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# dense side: phenomenological renormalization
for W in 8 10 12 14 16 18; do $PY $CODE/tm2.py $W "$(grid 1.62 1.7601 0.01)" > pr_W$W.txt; done
$PY $CODE/tm2.py 20 1.690,1.695,1.700,1.705,1.710 > pr_W20.txt
RHO=0 $PY $CODE/tm2.py 22 1.698,1.701,1.704 > pr_W22.txt
# lambda = 1: number of maximal independent sets
for W in 12 14 16 18 20; do $PY $CODE/tm2.py $W 0.0 > p0_W$W.txt; done
RHO=0 PI=0 $PY $CODE/tm2.py 22 0.0 > p0_W22.txt
# sparse side
for W in 10 12 14 15 16; do $PY $CODE/tm2.py $W "$(grid -3.6 -2.3999 0.04)" > sp_W$W.txt; done
RHO=0 PI=0 $PY $CODE/tm2.py 20 "$(grid -3.3 -2.6999 0.025)" > sp_W20.txt
# strips that cannot hold the perfect codes: disordered branch only
for W in 16 18; do PI=0 $PY $CODE/tm2.py $W -3.05,-3.00,-2.95,-2.90,-2.85 > sparse_incomm_W$W.txt; done
