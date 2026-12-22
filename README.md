# Rare jams of random sequential adsorption on the square lattice: code and data

Code and data for the manuscript *Rare jams of random sequential adsorption order at both ends: large deviations of the
random greedy independent set on the square lattice* (T. Rojas, in preparation for J. Stat. Mech.: Theory Exp.).

Archived on Zenodo: v1.0.0, [10.5281/zenodo.25544406](https://doi.org/10.5281/zenodo.25544406) (cited in the paper);
[10.5281/zenodo.25544405](https://doi.org/10.5281/zenodo.25544405) always resolves to the latest version.

Random sequential adsorption with nearest-neighbour exclusion on the L × L square torus is the random greedy maximal
independent set of the lattice. The rate function of its jamming density is computed over the whole support [1/5, 1/2]
with Markov-chain Monte Carlo over the deposition priorities (exact incremental update of the greedy jam, exponential
tilt on the number of particles, replica exchange, umbrella windows, multi-histogram reweighting). The flat (Edwards)
measure on the same jams, the maximal hard-core model, is studied by a window heat bath and by a transfer matrix on
strips. Straight rods (k = 2, 8) are a contrast case.

## Contents

| path | what |
|---|---|
| `code/mis.py`, `mis5.py` | tilted RSA with replica exchange: checkerboard order parameter; perfect-code order parameters |
| `code/umbrella.py`, `wham_fast.py` | umbrella windows in the number of particles; histogram reweighting |
| `code/static_mis.py` | flat ensemble: heat bath on 4 × 4 windows, replica exchange in μ = ln λ |
| `code/tm2.py`, `tm_static.py` | row transfer matrix of the flat ensemble (ARPACK in momentum sectors; a simpler independent version) |
| `code/ldrsa2.py` | straight rods of k sites; also the binary heap used by the other samplers |
| `code/s6_edwards.py`, `snapshots.py`, `var0.py`, `bench1d.py`, `cascade_stats.py` | matched-density runs, configurations of figure 1, direct sampling, one-dimensional benchmark, cost of the update |
| `code/fss_final.py`, `fss_pool.py`, `rho_c.py`, `tau_slots.py`, `sparse_analysis.py`, `rate_analysis.py`, `s6_merge.py`, `s6_tv.py`, `s6c_seeds.py`, `tm_pr.py`, `tm_sparse.py` | analysis |
| `code/figures.py` | the five figures |
| `code/tests/` | checks against exact small-torus results |
| `code/runs/` | the production runs, stage by stage, with their parameters |
| `data/` | production data |
| `figures/` | the figures as used in the paper |

## Data

| folder | content |
|---|---|
| `S0/` | one-dimensional ring, M = 120: ln P(n) from the sampler and exact |
| `S2/` | dense side of the tilted ensemble, L = 16 to 256 (`mis_L<L>_<start>_<sweeps>.npz`), and the reweighted curves of figure 3 |
| `S3/` | sparse side: tilt scans (`mis5_*`), umbrella runs on the full support (`umb_*`) and on ρ ≤ 0.26 (`sparse/umb_*`), the two branches of ψ(s), and `s_table.txt`, ρ(s) of an L = 20 tilt scan (`mis5_L20_10000.npz`) that sets the local tilts of the windows |
| `S4/` | flat ensemble, dense and sparse sides (`static_*`) |
| `S5/` | rods (`rex_L<L>_k<k>_<start>_<sweeps>.npz`) |
| `S6/` | matched-density profiles, one row per field; `*_merged.txt` are the tables behind `tv_L60.txt` and `tv_L100.txt` (figure 5) |
| `S7/` | configurations of figure 1 |
| `TM/` | strips of circumference W: dense side (`pr_*`), λ = 1 (`p0_*`), sparse side (`sp_*`; `sparse_incomm_*` for W = 16 and 18, which cannot hold the perfect codes) |

The `.npz` files hold time series, one row per replica and one column per measurement: `s` (tilt, or μ in `S4/`), `n`
(number of particles or rods), `m` (particles on even minus odd sites), `qa`, `qb` (squared moduli of the two perfect-code order
parameters), `S` (nematic order parameter), `st` (fraction of rods with an aligned parallel neighbour), `n0`, `kap`
(centre and stiffness of the umbrella windows), `swaps` (accepted exchanges), `dt` (wall time, s). `start` is `random`, `checker`,
`code` (perfect code), `ordered` (perfect code below the typical density, checkerboard above) or `aligned`.

Two runs are included but not used in the paper's results: `S4/static_L256_random_10000.npz`, which is not
equilibrated, and `S3/sparse/umb_L80_random_20000.npz`, which had not converged and was replaced by the run of 10⁵ sweeps.

## Reproducing

Python 3.12 with numpy 2.5, scipy 1.18, numba 0.68 and matplotlib 3.11 (the versions used).

```bash
export PYTHONPATH=$PWD/code
python code/tests/test_mis4.py 5 200000                 # tilted chain against the exact law on the 5 x 5 torus
python code/tests/test_static6.py                       # window heat bath against all 3644 jams of the 6 x 6 torus

(cd data/S2 && DSC=0.0032 TAG=S2_pool python ../../code/fss_pool.py 0.80 0.86 0.8294 32 mis_L*.npz)     # s_c, exponents, rho_c
(cd data/S3 && python ../../code/sparse_analysis.py mis5_L100_random_6000.npz mis5_L40_code_20000.npz,mis5_L80_code_20000.npz)   # s_c^-, rho_+
(cd data/S3 && python ../../code/rate_analysis.py 80 umb_L80_ordered_12000.npz)                          # P_L(1/5), I(1/2)
(cd data/S4 && TAG=S4 python ../../code/fss_pool.py 1.62 1.78 1.7011 32 static_L32_random*.npz static_L64_*.npz static_L128_*.npz)
python code/tm_pr.py                                    # mu_c of the flat ensemble
python code/tm_sparse.py                                # its sparse transition, and ln kappa
python code/s6_merge.py
for L in 60 100; do python code/s6_tv.py data/S6/s6_rsa_L${L}_merged.txt data/S6/s6_static_L${L}_merged.txt data/S6/tv_L$L.txt; done
python code/var0.py 100 40000 7                         # typical density and its variance
python code/figures.py                                  # all figures, into figures/
```

The scripts in `code/runs/` repeat the production runs and write to `rerun/`, for example
`PY=python THREADS=8 bash code/runs/S2_dense.sh`. All stages together took about ten hours on a 12-thread desktop
computer; the W = 22 strip needs about 7 GB of memory. Seeds are fixed in the code.

## Licence

Code: MIT (`LICENSE`). Data and figures: CC BY 4.0 (`data/LICENSE.md`).
